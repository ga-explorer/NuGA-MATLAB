classdef CGaGeometricSpaceCore < nuga.geometry.MotionModel
    %CGAGEOMETRICSPACECORE Shared CGA encoder/decoder logic (internal base class).
    %   Port of the private Python class nuga.geometry.canonical_cga._CGaGeometricSpaceCore.
    %   It is internal: use nuga.geometry.CanonicalCGaGeometricSpace or
    %   nuga.geometry.WittCGaGeometricSpace. It encodes and decodes CGA blades (OPNS and
    %   IPNS) and builds CGA versors; decoding follows Table 14.1 of Dorst, Fontijne and
    %   Mann, through the invariants inf ^ X and inf _| X.
    %
    %   The defaults implement the canonical layout (e_1..e_n, e_+, e_-) with
    %   e_o = (e_- - e_+)/2 and e_inf = e_+ + e_-. Subclasses with another layout
    %   (nuga.geometry.WittCGaGeometricSpace) override the layout hooks: eoCoefficient,
    %   euclideanCoordinates, the column writers (writeIpnsSphere, writeIpnsPlane,
    %   writeRotationPair, writeRotationPair3d, writeTranslationPair,
    %   writeOriginReflectionPair, minkowskiInner), sim, componentsType and the encoders,
    %   versor builders and decoder helpers that write or read coordinates directly.
    %
    %   Porting notes
    %   - The constructor has a zero-argument path for subclasses: they call
    %     obj@nuga.geometry.CGaGeometricSpaceCore() and set MinkowskiSpaceBase,
    %     EuclideanSpaceBase and the Hidden CgaEoVector, CgaEoNegVector, CgaEiNegVector,
    %     CgaEi themselves (EPlusIndex/EMinusIndex are canonical only, 1-based).
    %   - The Python static/class column writers (_write_ipns_sphere, ...) and
    %     _minkowski_inner are ordinary Hidden methods, so that the classmethod callers
    %     (writeDilationPair) reach the subclass writers; they return the updated matrix
    %     (m = obj.writeRotationPair(m, j, ...), j is a 1-based column).
    %   - The class attribute _components is the Hidden method componentsType (class name
    %     of the blade components, used through feval by makeComponents).
    %   - The NamedTuples CenterAndSquaredRadius and WeightAndCenter are structs with the
    %     fields Center, SquaredRadius and Weight, Center (Static Hidden factories
    %     centerAndSquaredRadius and weightAndCenter).
    %   - Python None is [] (probe points, centres). Points for the *FromPoints and
    %     *Round(euclideanSpaceBase, ...) encoders are separate arguments, as in Python.

    properties (SetAccess = protected)
        MinkowskiSpaceBase      % the CGA (Minkowski) quadratic space of dimension n + 2
        EuclideanSpaceBase      % the Euclidean base space of dimension n
    end

    properties (SetAccess = protected, Hidden)
        EPlusIndex = 0          % 1-based row of e_+ (Python _e_plus_index, canonical layout)
        EMinusIndex = 0         % 1-based row of e_- (Python _e_minus_index, canonical layout)
        CgaEiNegVector          % coordinates of -e_inf (Python _cga_ei_neg_vector)
        CgaEoVector             % coordinates of e_o (Python _cga_eo_vector)
        CgaEoNegVector          % coordinates of -e_o (Python _cga_eo_neg_vector)
        CgaEi                   % e_inf as a blade (Python _cga_ei)
    end

    properties (Dependent)
        Tolerances              % tolerances of the Minkowski space
    end

    properties (Dependent, Hidden)
        Dim                     % n + 2 (Python _dim)
        Space                   % the Minkowski space (Python _space)
    end

    properties (Constant, Hidden)
        InvSqrt2 = nuga.kernels.Utils.INV_SQRT2                     % Python _INV_SQRT2
        DefaultTolerance = 1e-12                                    % Python DEFAULT_TOLERANCE (Float64Utils.DefaultTolerance)
        OriginWeightRelativeTolerance = 64.0 * 2.220446049250313e-16 % Python _ORIGIN_WEIGHT_RELATIVE_TOLERANCE
    end

    % =====================================================================
    methods
        % ------------------------------------------------------------------ construction
        function obj = CGaGeometricSpaceCore(minkowskiSpaceBase, euclideanSpaceBase)
            %CGAGEOMETRICSPACECORE Canonical-layout CGA over a Minkowski space and its Euclidean base.
            %   With no arguments the object is left empty for a subclass constructor to fill.
            if nargin == 0
                return;
            end
            if ~minkowskiSpaceBase.IsMinkowski
                error('nuga:RuntimeError', 'Quadratic space has a non-Minkowski signature.');
            end
            if minkowskiSpaceBase.Dimensions - 2 ~= euclideanSpaceBase.Dimensions
                error('nuga:RuntimeError', 'Minkowski space dimensions must be Euclidean dimensions + 2.');
            end
            obj.MinkowskiSpaceBase = minkowskiSpaceBase;
            obj.EuclideanSpaceBase = euclideanSpaceBase;
            dim = minkowskiSpaceBase.Dimensions;
            obj.EPlusIndex = dim - 1;
            obj.EMinusIndex = dim;
            ei = zeros(dim, 1);
            ei(dim - 1) = 1.0;
            ei(dim) = 1.0;
            obj.CgaEiNegVector = -ei;
            eo = zeros(dim, 1);
            eo(dim - 1) = -0.5;
            eo(dim) = 0.5;
            obj.CgaEoVector = eo;
            obj.CgaEoNegVector = -eo;
            obj.CgaEi = minkowskiSpaceBase.vector(ei);
        end

        function t = get.Tolerances(obj)
            t = obj.MinkowskiSpaceBase.Tolerances;
        end

        function d = get.Dim(obj)
            d = obj.MinkowskiSpaceBase.Dimensions;
        end

        function s = get.Space(obj)
            s = obj.MinkowskiSpaceBase;
        end

        % ------------------------------------------------------------------ basic blades
        function r = getCgaEuclideanPart(obj, cgaBlade)
            %GETCGAEUCLIDEANPART The first n rows of the basis, re-orthonormalized in the Euclidean metric.
            if cgaBlade.SubspaceDimensions == 0
                r = obj.EuclideanSpaceBase.scalar(cgaBlade.Weight);
                return;
            end
            n = obj.EuclideanSpaceBase.Dimensions;
            basis = cgaBlade.BasisMatrix(1:n, :);
            r = obj.EuclideanSpaceBase.subspace(basis, cgaBlade.Weight, false);
        end

        function r = eo(obj, weight)
            %EO The origin vector e_o (times weight, default 1).
            if nargin < 2
                weight = 1.0;
            end
            v = zeros(obj.Dim, 1);
            v(end - 1) = -0.5;
            v(end) = 0.5;
            r = obj.Space.vector(v, 'Weight', weight);
        end

        function r = ei(obj, weight)
            %EI The infinity vector e_inf (times weight, default 1).
            if nargin < 2
                weight = 1.0;
            end
            v = zeros(obj.Dim, 1);
            v(end - 1) = 1.0;
            v(end) = 1.0;
            r = obj.Space.vector(v, 'Weight', weight);
        end

        function r = euclideanPseudoscalar(obj, weight)
            %EUCLIDEANPSEUDOSCALAR The Euclidean pseudoscalar e_1 ^ ... ^ e_n embedded in CGA (times weight).
            if nargin < 2
                weight = 1.0;
            end
            dim = obj.Dim;
            basis = zeros(dim, dim - 2);
            basis(1:dim - 2, :) = eye(dim - 2);
            r = nuga.CanonicalSubspace(obj.Space, basis, weight, true);
        end

        function r = euclideanSubspace(obj, euclideanDirection, setUnitWeight)
            %EUCLIDEANSUBSPACE Embeds a Euclidean blade: its basis goes into the first n rows.
            if nargin < 3
                setUnitWeight = false;
            end
            basisE = euclideanDirection.BasisMatrix;
            k = size(basisE, 2);
            if setUnitWeight
                weight = 1.0;
            else
                weight = euclideanDirection.Weight;
            end
            if k == 0
                r = obj.Space.scalar(weight);
                return;
            end
            m = zeros(obj.Dim, k);
            m = nuga.geometry.CGaGeometricSpaceCore.npAssign(m, 1:min(size(basisE, 1), obj.Dim), 1:k, basisE);
            r = obj.Space.subspace(m, weight, true);
        end

        function r = point(obj, vgaPoint, weight)
            %POINT The null vector p + e_o + |p|^2/2 e_inf (times weight, default 1).
            if nargin < 3
                weight = 1.0;
            end
            dim = obj.Dim;
            nEuclid = dim - 2;
            p = nuga.geometry.Vectors.vec(vgaPoint);
            if numel(p) ~= nEuclid
                error('nuga:ValueError', 'Point dimension must be %d to match the Euclidean subspace of this Minkowski space.', nEuclid);
            end
            q = zeros(dim, 1);
            q(1:nEuclid) = p;
            normSq = 0.0;
            for i = 1:nEuclid
                normSq = normSq + p(i) * p(i);
            end
            q(dim - 1) = -0.5 + 0.5 * normSq;
            q(dim) = 0.5 + 0.5 * normSq;
            r = obj.Space.vector(q, 'Weight', weight);
        end

        function r = ipnsHyperPlane(obj, normal, distance, weight)
            %IPNSHYPERPLANE pi = n + delta e_inf: the points with n . x = delta.
            if nargin < 4
                weight = 1.0;
            end
            if isempty(normal)
                error('nuga:ValueError', 'normal');
            end
            dim = obj.Dim;
            nEuc = dim - 2;
            nv = nuga.geometry.Vectors.vec(normal);
            if numel(nv) ~= nEuc
                error('nuga:ValueError', 'Normal dimension must be %d.', nEuc);
            end
            if ~isfinite(distance)
                error('nuga:ValueError', 'Distance must be finite.');
            end
            v = zeros(dim, 1);
            v(1:nEuc) = nv;
            v(nEuc + 1) = distance;
            v(nEuc + 2) = distance;
            r = obj.Space.vector(v, 'Weight', weight);
        end

        function r = opnsRoundSeed(obj, p, squaredRadius, weight)
            %OPNSROUNDSEED S = p + e_o + (|p|^2 + rho^2)/2 e_inf.
            if nargin < 4
                weight = 1.0;
            end
            dim = obj.Dim;
            nEuclid = dim - 2;
            pv = nuga.geometry.Vectors.vec(p);
            if numel(pv) ~= nEuclid
                error('nuga:ValueError', 'Point dimension must be %d to match the Euclidean subspace of this Minkowski space.', nEuclid);
            end
            v = zeros(dim, 1);
            v(1:nEuclid) = pv;
            pSq = 0.0;
            for i = 1:nEuclid
                pSq = pSq + pv(i) * pv(i);
            end
            v(dim - 1) = 0.5 * (pSq - 1.0) + 0.5 * squaredRadius;
            v(dim) = 0.5 * (pSq + 1.0) + 0.5 * squaredRadius;
            r = obj.Space.vector(v, 'Weight', weight);
        end

        % ------------------------------------------------------------------ OPNS encoders
        function r = opnsDirection(obj, attitude, weight)
            %OPNSDIRECTION E ^ e_inf (Table 14.1: inf ^ X = 0, inf _| X = 0).
            if nargin < 3
                weight = 1.0;
            end
            dim = obj.Dim;
            nEuc = dim - 2;
            k = attitude.SubspaceDimensions;
            m = zeros(dim, k + 1);
            m = nuga.geometry.CGaGeometricSpaceCore.npAssign(m, 1:nEuc, 1:k, ...
                nuga.geometry.CGaGeometricSpaceCore.headRows(attitude.BasisMatrix, nEuc));
            m(dim - 1, k + 1) = nuga.geometry.CGaGeometricSpaceCore.InvSqrt2;
            m(dim, k + 1) = nuga.geometry.CGaGeometricSpaceCore.InvSqrt2;
            r = obj.Space.subspace(m, weight * attitude.Weight * sqrt(2.0), true);
        end

        function r = opnsFlatFromPoints(obj, euclideanSpaceBase, varargin)
            %OPNSFLATFROMPOINTS OPNS flat through points (given as separate arguments).
            [attitude, center] = euclideanSpaceBase.getAffineFlatAttitudeCenter( ...
                nuga.geometry.CGaGeometricSpaceCore.pointList(varargin));
            r = obj.opnsFlat(center, attitude);
        end

        function r = opnsFlat(obj, center, attitude, weight)
            %OPNSFLAT p ^ E ^ e_inf (Table 14.1: inf ^ X = 0, inf _| X ~= 0).
            if nargin < 4
                weight = 1.0;
            end
            dim = obj.Dim;
            nEuc = dim - 2;
            k = attitude.SubspaceDimensions;
            m = zeros(dim, k + 2);
            col0 = obj.centerColumn(center);
            m(:, 1) = col0;
            m = nuga.geometry.CGaGeometricSpaceCore.npAssign(m, 1:nEuc, 2:k + 1, ...
                nuga.geometry.CGaGeometricSpaceCore.headRows(attitude.BasisMatrix, nEuc));
            m(dim - 1, k + 2) = 1.0;
            m(dim, k + 2) = 1.0;
            r = obj.Space.subspace(m, attitude.Weight * weight, false);
        end

        function r = opnsTangent(obj, center, attitude, weight)
            %OPNSTANGENT p ^ T_p[E] (Table 14.1: inf ^ X ~= 0, inf _| X ~= 0, X^2 = 0).
            %   A tangent is the round of squared radius 0.
            if nargin < 4
                weight = 1.0;
            end
            r = obj.opnsRound(center, attitude, 0.0, weight);
        end

        function r = opnsRealRound(obj, euclideanSpaceBase, varargin)
            %OPNSREALROUND OPNS real round through points (given as separate arguments).
            [attitude, center, radius] = euclideanSpaceBase.getSubspaceSphere( ...
                nuga.geometry.CGaGeometricSpaceCore.pointList(varargin));
            r = obj.opnsRound(center, attitude, radius * radius);
        end

        function r = opnsImaginaryRound(obj, euclideanSpaceBase, varargin)
            %OPNSIMAGINARYROUND OPNS imaginary round (rho^2 < 0) on the sphere through points.
            [attitude, center, radius] = euclideanSpaceBase.getSubspaceSphere( ...
                nuga.geometry.CGaGeometricSpaceCore.pointList(varargin));
            r = obj.opnsRound(center, attitude, -radius * radius);
        end

        function r = opnsRound(obj, center, attitude, squaredRadius, weight)
            %OPNSROUND S ^ T_c[E] with S = e_o + c + (|c|^2 + rho^2)/2 e_inf.
            %   The basis is built orthonormal by nuga.geometry.ConformalRounds, which keeps the
            %   accuracy of rounds far from the origin.
            if nargin < 5
                weight = 1.0;
            end
            if isempty(center) || isempty(attitude)
                error('nuga:ValueError', 'center/attitude');
            end
            c = nuga.geometry.Vectors.vec(center);
            if numel(c) ~= obj.Dim - 2
                error('nuga:ValueError', 'Center dimension must be %d.', obj.Dim - 2);
            end
            [euclidean, weights, infinities, factor] = nuga.geometry.ConformalRounds.createBasis( ...
                c, attitude.BasisMatrix, squaredRadius, obj.nullSquaredNorms());
            m = obj.fromNullCoordinates(euclidean, weights, infinities);
            r = obj.Space.subspace(m, factor * attitude.Weight * weight, true);
        end

        % ------------------------------------------------------------------ IPNS encoders
        function r = ipnsDirection(obj, attitude, weight)
            %IPNSDIRECTION IPNS direction: the OPNS direction of the (signed) dual attitude.
            if nargin < 3
                weight = 1.0;
            end
            n = attitude.SpaceDimensions;
            if mod(n, 2) == 1
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            r = obj.opnsDirection(attitude.gaDual(sgn), weight);
        end

        function r = ipnsFlatFromPoints(obj, euclideanSpaceBase, varargin)
            %IPNSFLATFROMPOINTS IPNS flat through points (given as separate arguments).
            [attitude, center] = euclideanSpaceBase.getAffineFlatAttitudeCenter( ...
                nuga.geometry.CGaGeometricSpaceCore.pointList(varargin));
            r = obj.ipnsFlat(center, attitude);
        end

        function r = ipnsFlat(obj, center, attitude, weight)
            %IPNSFLAT Wedge of the IPNS hyperplanes a_i + (c . a_i) e_inf over the dual attitude E*.
            if nargin < 4
                weight = 1.0;
            end
            k = attitude.SubspaceDimensions;
            if nuga.geometry.CGaGeometricSpaceCore.isEven(k)
                parity = -1.0;
            else
                parity = 1.0;
            end
            star = attitude.gaDual(parity);
            if star.SubspaceDimensions == 0
                r = obj.Space.scalar(weight * star.Weight);
                return;
            end
            m = obj.translatedColumns(nuga.geometry.Vectors.vec(center), star.BasisMatrix);
            r = obj.Space.subspace(m, star.Weight * weight, false);
        end

        function r = ipnsFlatFromNormal(obj, signedDistance, normal, weight)
            %IPNSFLATFROMNORMAL C# IpnsFlat(signedDistance, normal, weight).
            %   The distance shifts only the first normal hyperplane.
            if nargin < 4
                weight = 1.0;
            end
            dim = obj.Dim;
            nEuclid = dim - 2;
            k = normal.SubspaceDimensions;
            if k == 0
                r = obj.Space.scalar(weight * normal.Weight);
                return;
            end
            m = zeros(dim, k);
            m = nuga.geometry.CGaGeometricSpaceCore.npAssign(m, 1:nEuclid, 1:k, ...
                nuga.geometry.CGaGeometricSpaceCore.headRows(normal.BasisMatrix, nEuclid));
            m(dim - 1, 1) = signedDistance;
            m(dim, 1) = signedDistance;
            r = obj.Space.subspace(m, normal.Weight * weight, false);
        end

        function r = ipnsTangent(obj, point, attitude, weight)
            %IPNSTANGENT IPNS tangent: the OPNS tangent of the dual attitude.
            if nargin < 4
                weight = 1.0;
            end
            r = obj.opnsTangent(point, attitude.gaDual(-1.0), weight);
        end

        function r = ipnsRealRound(obj, euclideanSpaceBase, varargin)
            %IPNSREALROUND IPNS real round through points (given as separate arguments).
            [attitude, center, radius] = euclideanSpaceBase.getSubspaceSphere( ...
                nuga.geometry.CGaGeometricSpaceCore.pointList(varargin));
            r = obj.ipnsRound(center, attitude, radius * radius);
        end

        function r = ipnsImaginaryRound(obj, euclideanSpaceBase, varargin)
            %IPNSIMAGINARYROUND IPNS imaginary round (rho^2 < 0) on the sphere through points.
            [attitude, center, radius] = euclideanSpaceBase.getSubspaceSphere( ...
                nuga.geometry.CGaGeometricSpaceCore.pointList(varargin));
            r = obj.ipnsRound(center, attitude, -radius * radius);
        end

        function r = ipnsRound(obj, center, attitude, squaredRadius, weight)
            %IPNSROUND IPNS round: the OPNS round of the dual attitude with -rho^2.
            if nargin < 5
                weight = 1.0;
            end
            r = obj.opnsRound(center, attitude.gaDual(-1.0), -squaredRadius, weight);
        end

        % ------------------------------------------------------------------ musical isomorphism
        function m = musicalIsomorphismMatrix(obj)
            %MUSICALISOMORPHISMMATRIX e_o -> -e_inf, e_inf -> -e_o written in the {e_+, e_-} basis.
            dim = obj.Dim;
            n = dim - 2;
            m = zeros(dim, dim);
            for i = 1:n
                m(i, i) = 1.0;
            end
            ep = n + 1;
            em = n + 2;
            m(ep, ep) = 1.25;
            m(em, ep) = 0.75;
            m(ep, em) = -0.75;
            m(em, em) = -1.25;
        end

        function s = musicalIsomorphism(obj)
            %MUSICALISOMORPHISM A single metric reflection in e_+ + 3 e_-.
            if obj.Space.IsEuclidean
                s = obj.identity();
                return;
            end
            dim = obj.Dim;
            normals = zeros(dim, 1);
            normals(dim - 1, 1) = 1.0;
            normals(dim, 1) = 3.0;
            s = obj.Space.similitude(normals);
        end

        % ------------------------------------------------------------------ versors
        function s = translation(obj, vgaTranslationVector)
            %TRANSLATION Translation by a Euclidean vector (identity below the geometric tolerance).
            a = nuga.geometry.Vectors.vec(vgaTranslationVector);
            dim = obj.Dim;
            n = dim - 2;
            if numel(a) ~= n
                error('nuga:ValueError', 'Translation vector must have dimension %d.', n);
            end
            aNorm = norm(a);
            if aNorm < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            normals = [a / aNorm, a / aNorm; zeros(2, 2)];
            normals(n + 1:dim, 2) = [-0.5; -0.5] * aNorm;
            s = obj.Space.similitude(normals);
        end

        function s = transversion(obj, vgaTransversionVector)
            %TRANSVERSION Special conformal transformation K_v = 1 - v e_o.
            a = nuga.geometry.Vectors.vec(vgaTransversionVector);
            dim = obj.Dim;
            n = dim - 2;
            if numel(a) ~= n
                error('nuga:ValueError', 'Transversion vector must have dimension %d.', n);
            end
            aNorm = norm(a);
            if aNorm < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            normals = [a / aNorm, a / aNorm; zeros(2, 2)];
            normals(n + 1:dim, 2) = [0.5; -0.5] * aNorm;
            s = obj.Space.similitude(normals);
        end

        function s = scaling(obj, centerOrFactor, scalingFactor)
            %SCALING scaling(s) about the origin or scaling(center, s): reflections in two concentric spheres.
            n = obj.Dim - 2;
            aboutOrigin = nargin < 3 || isempty(scalingFactor);
            if aboutOrigin
                scalingFactor = centerOrFactor;
            end
            sc = nuga.geometry.CGaGeometricSpaceCore.toFloat(scalingFactor);
            if ~(sc > 0.0) || ~isfinite(sc)
                error('nuga:ValueError', 'Scale must be positive and finite.');
            end
            if aboutOrigin
                c = zeros(n, 1);
            else
                if isempty(centerOrFactor)
                    error('nuga:ValueError', 'center');
                end
                c = nuga.geometry.Vectors.vec(centerOrFactor);
                if numel(c) ~= n
                    error('nuga:ValueError', 'Center dimension must match the Euclidean base space (%d).', n);
                end
            end
            if abs(sc - 1.0) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            % Spheres of squared radius sc * r (applied second) and r (applied first) about c, with r = 1 + |c|^2. Every r gives
            % the same versor. This one keeps the Euclidean size of the normals close to their metric size, far from the origin too.
            r = 1.0 + sum(c .* c);
            e = 0.5 * (sum(c .* c) - [sc * r, r]);
            s = obj.Space.similitude([c, c; e - 0.5; e + 0.5]);
        end

        function s = euclideanSimilitude(obj, euclideanVersor)
            %EUCLIDEANSIMILITUDE Embeds x -> s R x: the reflections of R, a dilation about the origin, and -I when s < 0.
            if isempty(euclideanVersor)
                error('nuga:ValueError', 'euclidean_versor');
            end
            dim = obj.Dim;
            normalsE = double(euclideanVersor.ReflectionVectorsMatrix);
            [nEuclid, k] = size(normalsE);
            if nEuclid ~= dim - 2
                error('nuga:ValueError', ['Euclidean versor dimensions (%d) do not match the Euclidean subspace ' ...
                    'dimensions of this CGA space (%d).'], nEuclid, dim - 2);
            end
            scale = euclideanVersor.ScalingFactor;
            if scale == 0.0
                error('nuga:ValueError', 'A similitude with zero scale has no conformal embedding.');
            end
            absScale = abs(scale);
            needsDilation = abs(absScale - 1.0) > obj.Tolerances.Geometric;
            needsInversion = scale < 0.0;
            colCount = k + 2 * needsDilation + 2 * needsInversion;
            if colCount == 0
                s = obj.identity();
                return;
            end
            m = zeros(dim, colCount);
            m(1:nEuclid, 1:k) = normalsE;
            j = k + 1;
            if needsDilation
                m = obj.writeDilationPair(m, j, dim, [], absScale);
                j = j + 2;
            end
            if needsInversion
                m = obj.writeOriginReflectionPair(m, j, dim);
            end
            s = obj.sim(m);
        end

        function s = euclideanRotation(obj, euclideanRotation)
            %EUCLIDEANROTATION Embeds an n x n rotation matrix (identity on e_+, e_-).
            dim = obj.Dim;
            n = dim - 2;
            r = double(euclideanRotation);
            if ~isequal(size(r), [n, n])
                error('nuga:ValueError', 'Rotation matrix must match Euclidean dimensions.');
            end
            m = zeros(dim, dim);
            m(1:n, 1:n) = r;
            m(n + 1, n + 1) = 1.0;
            m(n + 2, n + 2) = 1.0;
            s = obj.Space.similitudeFromIsometryMatrix(m, 1.0);
        end

        function s = originHyperPlaneReflection(obj, euclideanNormal)
            %ORIGINHYPERPLANEREFLECTION Reflection in the hyperplane through the origin with the given normal.
            if isempty(euclideanNormal)
                error('nuga:ValueError', 'euclidean_normal');
            end
            dim = obj.Dim;
            n = dim - 2;
            nv = nuga.geometry.Vectors.vec(euclideanNormal);
            if numel(nv) ~= n
                error('nuga:ValueError', 'Normal dimension must be %d.', n);
            end
            m = zeros(dim, 1);
            m(1:n, 1) = nv;
            s = obj.sim(m);
        end

        function s = sphericalInversion(obj, euclideanCenter, squaredRadius)
            %SPHERICALINVERSION Reflection in the IPNS hypersphere (centre, rho^2).
            s = obj.sim(obj.ipnsHyperSphere(euclideanCenter, squaredRadius).BasisMatrix);
        end

        function s = originReflection(obj)
            %ORIGINREFLECTION Reflections in e_+ and e_- (versor o ^ inf, x -> -x).
            dim = obj.Dim;
            m = zeros(dim, 2);
            m = obj.writeOriginReflectionPair(m, 1, dim);
            s = obj.sim(m);
        end

        function s = circleReflection(obj, sphereEuclideanCenter, sphereSquaredRadius, planeBivector, planeOriginDistance)
            %CIRCLEREFLECTION Reflection in the sphere followed by the reflection in the plane.
            if isempty(sphereEuclideanCenter)
                error('nuga:ValueError', 'sphere_euclidean_center');
            end
            dim = obj.Dim;
            n = dim - 2;
            c = nuga.geometry.Vectors.vec(sphereEuclideanCenter);
            if numel(c) ~= n
                error('nuga:ValueError', 'Center dimension must be %d.', n);
            end
            unitNormal = obj.getPlaneUnitNormal(planeBivector);
            m = zeros(dim, 2);
            col0 = obj.writeIpnsSphere(zeros(dim, 1), c, sphereSquaredRadius, dim);
            col1 = obj.writeIpnsPlane(zeros(dim, 1), unitNormal, planeOriginDistance, dim);
            m(:, 1) = col0;
            m(:, 2) = col1;
            s = obj.sim(m);
        end

        function s = scaledRigidBodyMotion(obj, scalingFactor, euclideanTranslationVector, rotationPlaneBivector, ...
                rotationPlaneOriginDistance, rotationAngle)
            %SCALEDRIGIDBODYMOTION x -> s R(x) + t; R rotates in the plane of the 2-blade about the flat through delta u.
            if isempty(euclideanTranslationVector)
                error('nuga:ValueError', 'euclidean_translation_vector');
            end
            if isempty(rotationPlaneBivector)
                error('nuga:ValueError', 'rotation_plane_bivector');
            end
            ang = nuga.geometry.Vectors.angle(rotationAngle);
            dim = obj.Dim;
            n = dim - 2;
            if ~(scalingFactor > 0.0) || ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be positive and finite.');
            end
            t = nuga.geometry.Vectors.vec(euclideanTranslationVector);
            if numel(t) ~= n
                error('nuga:ValueError', 'Translation dimension must be %d.', n);
            end
            if ~isfinite(rotationPlaneOriginDistance)
                error('nuga:ValueError', 'Rotation center distance must be finite.');
            end
            tNorm = norm(t);
            needsScale = abs(scalingFactor - 1.0) > obj.Tolerances.Geometric;
            needsTranslation = tNorm > obj.Tolerances.Geometric;
            needsRotation = abs(ang.RadiansValue) > obj.Tolerances.Geometric && rotationPlaneBivector.Weight ~= 0.0;
            if needsRotation
                if rotationPlaneBivector.SubspaceDimensions ~= 2
                    error('nuga:ValueError', 'The rotation plane must be a grade-2 subspace.');
                end
                if rotationPlaneBivector.SpaceDimensions ~= n
                    error('nuga:ValueError', 'Rotation plane ambient dimension must be %d.', n);
                end
            end
            colCount = 2 * needsTranslation + 2 * needsScale + 2 * needsRotation;
            if colCount == 0
                s = obj.identity();
                return;
            end
            m = zeros(dim, colCount);
            j = 1;
            if needsTranslation
                m = obj.writeTranslationPair(m, j, dim, t / tNorm, tNorm);
                j = j + 2;
            end
            if needsScale
                m = obj.writeDilationPair(m, j, dim, [], scalingFactor);
                j = j + 2;
            end
            if needsRotation
                u = double(rotationPlaneBivector.basisVector(1));
                v = double(rotationPlaneBivector.basisVector(2));
                [c, sn] = ang.halfPolarAngle();
                sn = sn * sign(rotationPlaneBivector.Weight);
                pivot = rotationPlaneOriginDistance * u;
                m = obj.writeRotationPair(m, j, dim, u, v, c, sn, pivot);
            end
            s = obj.sim(m);
        end

        function s = loxodromicTransformation(obj, a, b, factor)
            %LOXODROMICTRANSFORMATION Two C# overloads.
            %   loxodromicTransformation(sourcePoint, sinkPoint, dilationRotationFactor):
            %   hyperbolic map with fixed points a and b.
            %   loxodromicTransformation(translationDir, translationDist, scalingFactor):
            %   x -> s x + d w (b is a scalar).
            if isempty(a) || isempty(b)
                error('nuga:ValueError', 'arguments');
            end
            if isscalar(b)
                s = obj.loxodromicDilationTranslation(a, nuga.geometry.CGaGeometricSpaceCore.toFloat(b), factor);
                return;
            end
            dim = obj.Dim;
            n = dim - 2;
            av = nuga.geometry.Vectors.vec(a);
            bv = nuga.geometry.Vectors.vec(b);
            if numel(av) ~= n || numel(bv) ~= n
                error('nuga:ValueError', 'Points must have dimension %d.', n);
            end
            if ~isfinite(factor)
                error('nuga:ValueError', 'Factor must be finite.');
            end
            aSq = 0.0;
            bSq = 0.0;
            abSq = 0.0;
            for i = 1:n
                aSq = aSq + av(i) * av(i);
                bSq = bSq + bv(i) * bv(i);
                d = av(i) - bv(i);
                abSq = abSq + d * d;
            end
            if ~(sqrt(abSq) > obj.Tolerances.Geometric * max(1.0, sqrt(max(aSq, bSq))))
                error('nuga:ValueError', 'Source and sink points must be distinct.');
            end
            if abs(factor) <= obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            alpha = exp(-0.5 * factor);
            beta = exp(0.5 * factor);
            m = zeros(dim, 2);
            for i = 1:n
                m(i, 1) = alpha * av(i) - beta * bv(i);
                m(i, 2) = av(i) - bv(i);
            end
            m(dim - 1, 1) = alpha * (-0.5 + 0.5 * aSq) - beta * (-0.5 + 0.5 * bSq);
            m(dim, 1) = alpha * (0.5 + 0.5 * aSq) - beta * (0.5 + 0.5 * bSq);
            m(dim - 1, 2) = 0.5 * (aSq - bSq);
            m(dim, 2) = 0.5 * (aSq - bSq);
            s = obj.sim(m);
        end

        function s = circularRotation(obj, varargin)
            %CIRCULARROTATION Two C# overloads.
            %   circularRotation(sphereCenter, sphereSquaredRadius, planeBlade, planeOriginDistance, angle)
            %   circularRotation(center, radius, rotationPlaneNormal, angle): the circle in the
            %   plane through the centre.
            dim = obj.Dim;
            n = dim - 2;
            if numel(varargin) == 5
                [center, sqRadius, planeBlade, planeDistance, ang] = varargin{:};
                if isempty(center)
                    error('nuga:ValueError', 'sphere_euclidean_center');
                end
                c = nuga.geometry.Vectors.vec(center);
                if numel(c) ~= n
                    error('nuga:ValueError', 'Center dimension must be %d.', n);
                end
                sphere = obj.writeIpnsSphere(zeros(dim, 1), c, sqRadius, dim);
                plane = obj.writeIpnsPlane(zeros(dim, 1), obj.getPlaneUnitNormal(planeBlade), planeDistance, dim);
                s = obj.circularRotationCore(sphere, plane, ang);
                return;
            end
            if numel(varargin) ~= 4
                % Python tuple unpacking of the wrong number of arguments
                if numel(varargin) < 4
                    error('nuga:ValueError', 'not enough values to unpack (expected 4, got %d)', numel(varargin));
                end
                error('nuga:ValueError', 'too many values to unpack (expected 4)');
            end
            [center, radius, normal, ang] = varargin{:};
            if isempty(center) || isempty(normal)
                error('nuga:ValueError', 'center/normal');
            end
            c = nuga.geometry.Vectors.vec(center);
            nv = nuga.geometry.Vectors.vec(normal);
            if numel(c) ~= n || numel(nv) ~= n
                error('nuga:ValueError', 'Center and normal must have dimension %d.', n);
            end
            if ~(abs(radius) > obj.Tolerances.Zero) || ~isfinite(radius)
                error('nuga:ValueError', 'Radius must be non-zero and finite.');
            end
            normNorm = norm(nv);
            if ~(normNorm > obj.Tolerances.Zero)
                error('nuga:ValueError', 'Plane normal cannot be zero.');
            end
            unit = zeros(n, 1);
            distance = 0.0;
            for i = 1:n
                unit(i) = nv(i) / normNorm;
                distance = distance + unit(i) * c(i);
            end
            sphere = obj.writeIpnsSphere(zeros(dim, 1), c, radius * radius, dim);
            plane = obj.writeIpnsPlane(zeros(dim, 1), unit, distance, dim);
            s = obj.circularRotationCore(sphere, plane, ang);
        end

        % general reflections
        function s = hyperPlaneReflection(obj, euclideanNormal, originDistance)
            %HYPERPLANEREFLECTION Reflection in the hyperplane n . x = delta.
            dim = obj.Dim;
            n = dim - 2;
            nv = nuga.geometry.Vectors.vec(euclideanNormal);
            if numel(nv) ~= n
                error('nuga:ValueError', 'Normal dimension must be %d.', n);
            end
            m = zeros(dim, 1);
            m(1:n, 1) = nv;
            m(dim - 1, 1) = originDistance;
            m(dim, 1) = originDistance;
            s = obj.sim(m);
        end

        function s = pointReflection(obj, euclideanPoint)
            %POINTREFLECTION Reflection in a point (n hyperplanes through it).
            dim = obj.Dim;
            n = dim - 2;
            p = nuga.geometry.Vectors.vec(euclideanPoint);
            if numel(p) ~= n
                error('nuga:ValueError', 'Point dimension must be %d.', n);
            end
            m = zeros(dim, n);
            for i = 1:n
                m(i, i) = 1.0;
                m(dim - 1, i) = p(i);
                m(dim, i) = p(i);
            end
            s = obj.sim(m);
        end

        function s = translationFromPoints(obj, fromPoint, toPoint)
            %TRANSLATIONFROMPOINTS Translation that maps fromPoint to toPoint.
            n = obj.Dim - 2;
            a = nuga.geometry.Vectors.vec(fromPoint);
            b = nuga.geometry.Vectors.vec(toPoint);
            if numel(a) ~= n || numel(b) ~= n
                error('nuga:ValueError', 'Points must have dimension %d.', n);
            end
            s = obj.translation(b - a);
        end

        % rotations
        function s = euclideanRotationFromPlaneAngle(obj, varargin)
            %EUCLIDEANROTATIONFROMPLANEANGLE (plane2Blade, angle) or (u, v, angle) (u turns towards v).
            dim = obj.Dim;
            n = dim - 2;
            if numel(varargin) == 2
                plane = varargin{1};
                ang = nuga.geometry.Vectors.angle(varargin{2});
                if isempty(plane)
                    error('nuga:ValueError', 'plane_bivector');
                end
                if plane.SubspaceDimensions ~= 2
                    error('nuga:ValueError', 'The subspace must be a 2D plane (grade 2).');
                end
                if plane.SpaceDimensions ~= n
                    error('nuga:ValueError', 'Plane ambient dimension must be %d.', n);
                end
                sgn = sign(plane.Weight);
                if sgn == 0 || abs(ang.RadiansValue) < obj.Tolerances.Geometric
                    s = obj.identity();
                    return;
                end
                u = double(plane.basisVector(1));
                v = double(plane.basisVector(2));
                [c, sn] = ang.halfPolarAngle();
                sn = sn * sgn;
                m = zeros(dim, 2);
                m = obj.writeRotationPair(m, 1, dim, u, v, c, sn);
                s = obj.sim(m);
                return;
            end
            if numel(varargin) < 3
                error('nuga:IndexError', 'tuple index out of range');
            end
            uIn = varargin{1};
            vIn = varargin{2};
            ang = nuga.geometry.Vectors.angle(varargin{3});
            if isempty(uIn) || isempty(vIn)
                error('nuga:ValueError', 'u/v');
            end
            u = nuga.geometry.Vectors.vec(uIn);
            v = nuga.geometry.Vectors.vec(vIn);
            if numel(u) ~= n || numel(v) ~= n
                error('nuga:ValueError', 'Vectors must have dimension %d.', n);
            end
            if abs(ang.RadiansValue) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            uNorm = norm(u);
            if ~(uNorm > obj.Tolerances.Zero)
                error('nuga:ValueError', 'Vectors must span a 2D plane.');
            end
            uh = zeros(n, 1);
            vh = zeros(n, 1);
            dt = 0.0;
            for i = 1:n
                uh(i) = u(i) / uNorm;
                dt = dt + uh(i) * v(i);
            end
            vSq = 0.0;
            for i = 1:n
                vh(i) = v(i) - dt * uh(i);
                vSq = vSq + vh(i) * vh(i);
            end
            vNorm = sqrt(vSq);
            if ~(vNorm > obj.Tolerances.Geometric * max(1.0, norm(v)))
                error('nuga:ValueError', 'Vectors must span a 2D plane.');
            end
            vh = vh / vNorm;
            [c, sn] = ang.halfPolarAngle();
            m = zeros(dim, 2);
            m = obj.writeRotationPair(m, 1, dim, uh, vh, c, sn);
            s = obj.sim(m);
        end

        function s = euclideanRotation2d(obj, angle)
            %EUCLIDEANROTATION2D Rotation about the origin of a 2D Euclidean space.
            ang = nuga.geometry.Vectors.angle(angle);
            obj.checkDim(2, 'This method is only valid for 2D Euclidean spaces.');
            if abs(ang.RadiansValue) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            [c, sn] = ang.halfPolarAngle();
            m = zeros(obj.Dim, 2);
            m = obj.writeRotationPair(m, 1, obj.Dim, [1.0; 0.0], [0.0; 1.0], c, sn);
            s = obj.sim(m);
        end

        function s = euclideanRotationAroundPoint2d(obj, euclideanPoint, angle)
            %EUCLIDEANROTATIONAROUNDPOINT2D Rotation about a point of a 2D Euclidean space.
            ang = nuga.geometry.Vectors.angle(angle);
            obj.checkDim(2, 'This method is only valid for 2D Euclidean spaces.');
            if abs(ang.RadiansValue) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            [c, sn] = ang.halfPolarAngle();
            p = nuga.geometry.Vectors.vec(euclideanPoint, 2);
            m = zeros(obj.Dim, 2);
            m = obj.writeRotationPair(m, 1, obj.Dim, [1.0; 0.0], [0.0; 1.0], c, sn, [p(1); p(2)]);
            s = obj.sim(m);
        end

        function s = euclideanRotation3d(obj, axisDirection, angle)
            %EUCLIDEANROTATION3D Rotation about an axis through the origin of a 3D Euclidean space.
            ang = nuga.geometry.Vectors.angle(angle);
            obj.checkDim(3, 'This method is only valid for 3D Euclidean spaces.');
            if abs(ang.RadiansValue) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            [~, u, v] = obj.getAxisFrame3d(axisDirection);
            [c, sn] = ang.halfPolarAngle();
            m = zeros(obj.Dim, 2);
            m = obj.writeRotationPair3d(m, 1, obj.Dim, u, v, c, sn, 0.0, 0.0);
            s = obj.sim(m);
        end

        function s = euclideanRotationAroundAxis3d(obj, euclideanPoint, axisDirection, angle)
            %EUCLIDEANROTATIONAROUNDAXIS3D Rotation about the axis through a point of a 3D Euclidean space.
            ang = nuga.geometry.Vectors.angle(angle);
            obj.checkDim(3, 'This method is only valid for 3D Euclidean spaces.');
            if abs(ang.RadiansValue) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            [~, u, v] = obj.getAxisFrame3d(axisDirection);
            [c, sn] = ang.halfPolarAngle();
            p = nuga.geometry.Vectors.vec(euclideanPoint, 3);
            m = zeros(obj.Dim, 2);
            m = obj.writeRotationPair3d(m, 1, obj.Dim, u, v, c, sn, p.' * u, p.' * v);
            s = obj.sim(m);
        end

        function s = euclideanRotationFromAxisAngle3d(obj, axis, angle)
            %EUCLIDEANROTATIONFROMAXISANGLE3D Same as euclideanRotation3d.
            s = obj.euclideanRotation3d(axis, angle);
        end

        function s = screwMotion3d(obj, euclideanAxisPoint, axisDirection, rotationAngle, translationDistance)
            %SCREWMOTION3D Rotation about an axis followed by a translation along it (3D).
            ang = nuga.geometry.Vectors.angle(rotationAngle);
            obj.checkDim(3, 'Screw motion is only valid for 3D Euclidean spaces.');
            dim = obj.Dim;
            needsRot = abs(ang.RadiansValue) > obj.Tolerances.Geometric;
            needsTr = abs(translationDistance) > obj.Tolerances.Geometric;
            if ~needsRot && ~needsTr
                s = obj.identity();
                return;
            end
            [d, u, v] = obj.getAxisFrame3d(axisDirection);
            m = zeros(dim, 2 * needsRot + 2 * needsTr);
            j = 1;
            if needsRot
                [c, sn] = ang.halfPolarAngle();
                p = nuga.geometry.Vectors.vec(euclideanAxisPoint, 3);
                m = obj.writeRotationPair3d(m, j, dim, u, v, c, sn, p.' * u, p.' * v);
                j = j + 2;
            end
            if needsTr
                m = obj.writeTranslationPair(m, j, dim, [d(1); d(2); d(3)], translationDistance);
            end
            s = obj.sim(m);
        end

        function s = motorFromDualQuaternion3d(obj, dualQuaternion)
            %MOTORFROMDUALQUATERNION3D Rigid motion of a dual quaternion (rotation first, then translation).
            obj.checkDim(3, 'This method is only valid for 3D Euclidean spaces.');
            [r, t] = nuga.geometry.Vectors.rotationTranslation(dualQuaternion);
            s = obj.translation([t(1); t(2); t(3)]).compose(obj.euclideanRotationFromQuaternion3d(r));
        end

        % PGA (CGA_0 subalgebra) versors
        function s = pgaTranslation(obj, pgaTranslationVector)
            %PGATRANSLATION Same as translation.
            s = obj.translation(pgaTranslationVector);
        end

        function s = pgaHyperPlaneReflection(obj, euclideanNormal, originDistance)
            %PGAHYPERPLANEREFLECTION Same as hyperPlaneReflection.
            s = obj.hyperPlaneReflection(euclideanNormal, originDistance);
        end

        function s = pgaEuclideanRotationAroundPoint2d(obj, euclideanPoint, angle)
            %PGAEUCLIDEANROTATIONAROUNDPOINT2D Same as euclideanRotationAroundPoint2d.
            s = obj.euclideanRotationAroundPoint2d(euclideanPoint, angle);
        end

        function s = pgaEuclideanRotationAroundAxis3d(obj, euclideanPoint, axisDirection, angle)
            %PGAEUCLIDEANROTATIONAROUNDAXIS3D Same as euclideanRotationAroundAxis3d.
            s = obj.euclideanRotationAroundAxis3d(euclideanPoint, axisDirection, angle);
        end

        function s = pgaScrewMotion3d(obj, euclideanAxisPoint, axisDirection, rotationAngle, translationDistance)
            %PGASCREWMOTION3D Same as screwMotion3d.
            s = obj.screwMotion3d(euclideanAxisPoint, axisDirection, rotationAngle, translationDistance);
        end

        function s = pgaEuclideanRotation(obj, euclideanRotation)
            %PGAEUCLIDEANROTATION Same as euclideanRotation.
            s = obj.euclideanRotation(euclideanRotation);
        end

        function s = pgaMotorFromDualQuaternion3d(obj, dualQuaternion)
            %PGAMOTORFROMDUALQUATERNION3D Rigid motion of a dual quaternion (rotation first, then translation).
            obj.checkDim(3, 'This method is only valid for 3D Euclidean spaces.');
            [r, t] = nuga.geometry.Vectors.rotationTranslation(dualQuaternion);
            s = obj.pgaTranslation(t).compose(obj.pgaEuclideanRotationFromQuaternion3d(r));
        end

        function s = pgaPointReflection(obj, euclideanPoint)
            %PGAPOINTREFLECTION Same as pointReflection.
            s = obj.pointReflection(euclideanPoint);
        end

        function s = pgaLineReflection3d(obj, pointOnLine, lineDirection)
            %PGALINEREFLECTION3D Half-turn about a line: rotation pair with cos(pi/2) = 0, sin(pi/2) = 1 written exactly.
            obj.checkDim(3, 'Line reflection is only valid for 3D Euclidean spaces.');
            [~, u, v] = obj.getAxisFrame3d(lineDirection);
            p = nuga.geometry.Vectors.vec(pointOnLine, 3);
            m = zeros(obj.Dim, 2);
            m = obj.writeRotationPair3d(m, 1, obj.Dim, u, v, 0.0, 1.0, p.' * u, p.' * v);
            s = obj.sim(m);
        end

        function s = pgaGlideReflection(obj, euclideanNormal, originDistance, translationVector)
            %PGAGLIDEREFLECTION Reflection in a hyperplane followed by a translation parallel to it.
            if isempty(euclideanNormal) || isempty(translationVector)
                error('nuga:ValueError', 'euclidean_normal/translation_vector');
            end
            dim = obj.Dim;
            n = dim - 2;
            nv = nuga.geometry.Vectors.vec(euclideanNormal);
            t = nuga.geometry.Vectors.vec(translationVector);
            if numel(nv) ~= n || numel(t) ~= n
                error('nuga:ValueError', 'Vectors must have dimension %d.', n);
            end
            nNorm = norm(nv);
            if ~(nNorm > obj.Tolerances.Zero)
                error('nuga:ValueError', 'Plane normal cannot be zero.');
            end
            tNorm = norm(t);
            if tNorm <= obj.Tolerances.Geometric
                s = obj.hyperPlaneReflection(nv, originDistance);
                return;
            end
            if abs(nv.' * t) > obj.Tolerances.Geometric * nNorm * tNorm
                error('nuga:ValueError', 'Translation vector must be orthogonal to the plane normal for a glide reflection.');
            end
            m = zeros(dim, 3);
            m(1:n, 1) = nv;
            m(dim - 1, 1) = originDistance;
            m(dim, 1) = originDistance;
            m = obj.writeTranslationPair(m, 2, dim, t / tNorm, tNorm);
            s = obj.sim(m);
        end

        function s = pgaMotorToAlignPlanes(obj, normalA, distA, normalB, distB)
            %PGAMOTORTOALIGNPLANES Maps the oriented plane A onto B: reflect in A, then in the bisector (half-turn if antiparallel).
            if isempty(normalA) || isempty(normalB)
                error('nuga:ValueError', 'normals');
            end
            dim = obj.Dim;
            n = dim - 2;
            a = nuga.geometry.Vectors.vec(normalA);
            b = nuga.geometry.Vectors.vec(normalB);
            if numel(a) ~= n || numel(b) ~= n
                error('nuga:ValueError', 'Normals must have dimension %d.', n);
            end
            normA = norm(a);
            normB = norm(b);
            if ~(normA > obj.Tolerances.Zero) || ~(normB > obj.Tolerances.Zero)
                error('nuga:ValueError', 'Plane normals cannot be zero.');
            end
            na = zeros(n, 1);
            nb = zeros(n, 1);
            bis = zeros(n, 1);
            bisSq = 0.0;
            for i = 1:n
                na(i) = a(i) / normA;
                nb(i) = b(i) / normB;
                bis(i) = na(i) + nb(i);
                bisSq = bisSq + bis(i) * bis(i);
            end
            deltaA = distA / normA;
            deltaB = distB / normB;
            bisNorm = sqrt(bisSq);
            m = zeros(dim, 2);
            c0 = zeros(dim, 1);
            c1 = zeros(dim, 1);
            if bisNorm > obj.Tolerances.Geometric
                bis = bis / bisNorm;
                c0 = obj.writeIpnsPlane(c0, bis, (deltaA + deltaB) / bisNorm, dim);
                c1 = obj.writeIpnsPlane(c1, na, deltaA, dim);
            else
                mid = 0.5 * (deltaA - deltaB);
                if n == 1
                    c0 = obj.writeIpnsPlane(c0, na, mid, dim);
                    c1 = obj.writeIpnsPlane(c1, na, deltaA, dim);
                else
                    tangent = zeros(n, 1);
                    maxIndex = 1;
                    for i = 2:n
                        if abs(na(i)) > abs(na(maxIndex))
                            maxIndex = i;
                        end
                    end
                    nextIndex = mod(maxIndex, n) + 1;   % Python (max_index + 1) % n, 1-based
                    tangent(nextIndex) = 1.0;
                    proj = na(nextIndex);
                    tSq = 0.0;
                    for i = 1:n
                        tangent(i) = tangent(i) - proj * na(i);
                        tSq = tSq + tangent(i) * tangent(i);
                    end
                    tangent = tangent / sqrt(tSq);
                    c0 = obj.writeIpnsPlane(c0, na, mid, dim);
                    c1 = obj.writeIpnsPlane(c1, tangent, 0.0, dim);
                end
            end
            m(:, 1) = c0;
            m(:, 2) = c1;
            s = obj.sim(m);
        end

        function s = pgaEuclideanRotationFromAxisAngle3d(obj, axis, angle)
            %PGAEUCLIDEANROTATIONFROMAXISANGLE3D Same as euclideanRotationFromAxisAngle3d.
            s = obj.euclideanRotationFromAxisAngle3d(axis, angle);
        end

        function s = pgaRigidBodyMotion(obj, euclideanTranslationVector, rotationPlaneBivector, ...
                rotationPlaneOriginDistance, rotationAngle)
            %PGARIGIDBODYMOTION scaledRigidBodyMotion with scale 1.
            s = obj.scaledRigidBodyMotion(1.0, euclideanTranslationVector, rotationPlaneBivector, ...
                rotationPlaneOriginDistance, rotationAngle);
        end

        function s = pgaTranslationFromPoints(obj, fromPoint, toPoint)
            %PGATRANSLATIONFROMPOINTS Same as translationFromPoints.
            n = obj.Dim - 2;
            a = nuga.geometry.Vectors.vec(fromPoint);
            b = nuga.geometry.Vectors.vec(toPoint);
            if numel(a) ~= n || numel(b) ~= n
                error('nuga:ValueError', 'Points must have dimension %d.', n);
            end
            s = obj.pgaTranslation(b - a);
        end

        function s = pgaEuclideanRotationFromPlaneAngle(obj, varargin)
            %PGAEUCLIDEANROTATIONFROMPLANEANGLE Same as euclideanRotationFromPlaneAngle.
            s = obj.euclideanRotationFromPlaneAngle(varargin{:});
        end

        function s = pgaEuclideanRotation2d(obj, angle)
            %PGAEUCLIDEANROTATION2D Same as euclideanRotation2d.
            s = obj.euclideanRotation2d(angle);
        end

        function s = pgaEuclideanRotation3d(obj, axisDirection, angle)
            %PGAEUCLIDEANROTATION3D Same as euclideanRotation3d.
            s = obj.euclideanRotation3d(axisDirection, angle);
        end

        function s = pgaOriginHyperPlaneReflection(obj, euclideanNormal)
            %PGAORIGINHYPERPLANEREFLECTION Same as originHyperPlaneReflection.
            s = obj.originHyperPlaneReflection(euclideanNormal);
        end

        function r = ipnsHyperSphere(obj, p, squaredRadius, weight)
            %IPNSHYPERSPHERE sigma = c + e_o + (|c|^2 - rho^2)/2 e_inf.
            if nargin < 4
                weight = 1.0;
            end
            if isempty(p)
                error('nuga:ValueError', 'p');
            end
            dim = obj.Dim;
            nEuclid = dim - 2;
            pv = nuga.geometry.Vectors.vec(p);
            if numel(pv) ~= nEuclid
                error('nuga:ValueError', 'Point dimension must be %d to match the Euclidean subspace of this Minkowski space.', nEuclid);
            end
            if ~isfinite(squaredRadius)
                error('nuga:ValueError', 'Squared radius must be finite.');
            end
            v = obj.writeIpnsSphere(zeros(dim, 1), pv, squaredRadius, dim);
            r = obj.Space.vector(v, 'Weight', weight);
        end

        function s = dilation(obj, alpha, euclideanCenter)
            %DILATION x -> c + alpha (x - c): the inversions in two concentric spheres.
            if isempty(euclideanCenter)
                error('nuga:ValueError', 'euclidean_center');
            end
            if ~(alpha > 0.0) || ~isfinite(alpha)
                error('nuga:ValueError', 'Scale must be positive and finite.');
            end
            dim = obj.Dim;
            n = dim - 2;
            c = nuga.geometry.Vectors.vec(euclideanCenter);
            if numel(c) ~= n
                error('nuga:ValueError', 'Center dimension must be %d.', n);
            end
            if abs(alpha - 1.0) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            m = zeros(dim, 2);
            m = obj.writeDilationPair(m, 1, dim, c, alpha);
            s = obj.sim(m);
        end

        function s = euclideanRotationFromQuaternion3d(obj, quaternion)
            %EUCLIDEANROTATIONFROMQUATERNION3D Rotation x -> q*x*conj(q) of a quaternion.
            %   quaternion is a numeric [w x y z] or a nuga.linalg.Quaternion, which is converted
            %   from its own sign convention. The axis and the angle theta = 2 atan2(|v|, w) go to
            %   euclideanRotation3d.
            obj.checkDim(3, 'This method is only valid for 3D Euclidean spaces.');
            q = nuga.geometry.Vectors.quaternion(quaternion);
            w = q(1);
            x = q(2);
            y = q(3);
            z = q(4);
            if ~all(isfinite([w, x, y, z]))
                error('nuga:ValueError', 'Quaternion components must be finite.');
            end
            vNorm = sqrt(x * x + y * y + z * z);
            qNorm = sqrt(w * w + vNorm * vNorm);
            if ~(qNorm > obj.Tolerances.Zero)
                error('nuga:ValueError', 'Quaternion cannot be zero.');
            end
            if vNorm == 0.0
                s = obj.identity();
                return;
            end
            radians = 2.0 * atan2(vNorm, w);
            s = obj.euclideanRotation3d([x / vNorm; y / vNorm; z / vNorm], radians);
        end

        function s = pgaEuclideanRotationFromQuaternion3d(obj, quaternion)
            %PGAEUCLIDEANROTATIONFROMQUATERNION3D Same as euclideanRotationFromQuaternion3d.
            s = obj.euclideanRotationFromQuaternion3d(quaternion);
        end

        % ------------------------------------------------------------------ classification
        function tf = isDirection(obj, b)
            %ISDIRECTION inf ^ X = 0 and inf _| X = 0.
            tf = obj.isEiWedgeZero(b) && obj.isEiContractionZero(b);
        end

        function tf = isFlat(obj, b)
            %ISFLAT Exactly one of inf ^ X and inf _| X vanishes.
            tf = obj.isEiWedgeZero(b) ~= obj.isEiContractionZero(b);
        end

        function tf = isTangent(obj, b)
            %ISTANGENT inf ^ X ~= 0, inf _| X ~= 0 and X^2 = 0.
            tf = ~obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b) && obj.isNullBlade(b);
        end

        function tf = isPointOrHyperSphere(obj, b)
            %ISPOINTORHYPERSPHERE IPNS vector with inf _| X ~= 0, or OPNS (n+1)-blade with inf ^ X ~= 0.
            k = b.SubspaceDimensions;
            tf = (k == 1 && ~obj.isEiContractionZero(b)) || (k == obj.Dim - 1 && ~obj.isEiWedgeZero(b));
        end

        function tf = isRound(obj, b)
            %ISROUND inf ^ X ~= 0, inf _| X ~= 0 and X^2 ~= 0.
            tf = ~obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b) && ~obj.isNullBlade(b);
        end

        function tf = isRoundOrTangent(obj, b)
            %ISROUNDORTANGENT inf ^ X ~= 0 and inf _| X ~= 0.
            tf = ~obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b);
        end

        function tf = isOpnsDirection(obj, b)
            %ISOPNSDIRECTION inf ^ X = 0 and inf _| X = 0.
            tf = obj.isEiWedgeZero(b) && obj.isEiContractionZero(b);
        end

        function tf = isOpnsHyperPlane(obj, b)
            %ISOPNSHYPERPLANE OPNS flat of grade n + 1.
            tf = b.SubspaceDimensions == obj.Dim - 1 && obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b);
        end

        function tf = isOpnsFlat(obj, b)
            %ISOPNSFLAT inf ^ X = 0 and inf _| X ~= 0.
            tf = obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b);
        end

        function tf = isOpnsTangent(obj, b)
            %ISOPNSTANGENT Same as isTangent.
            tf = obj.isTangent(b);
        end

        function tf = isOpnsHyperSphere(obj, b)
            %ISOPNSHYPERSPHERE OPNS round of grade n + 1.
            tf = b.SubspaceDimensions == obj.Dim - 1 && obj.isRound(b);
        end

        function tf = isOpnsPointOrHyperSphere(obj, b)
            %ISOPNSPOINTORHYPERSPHERE OPNS round or tangent of grade n + 1.
            tf = b.SubspaceDimensions == obj.Dim - 1 && ~obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b);
        end

        function tf = isOpnsRound(obj, b)
            %ISOPNSROUND Same as isRound.
            tf = obj.isRound(b);
        end

        function tf = isOpnsRoundOrTangent(obj, b)
            %ISOPNSROUNDORTANGENT inf ^ X ~= 0 and inf _| X ~= 0.
            tf = ~obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b);
        end

        function tf = isIpnsDirection(obj, b)
            %ISIPNSDIRECTION inf ^ X = 0 and inf _| X = 0.
            tf = obj.isEiWedgeZero(b) && obj.isEiContractionZero(b);
        end

        function tf = isIpnsHyperPlane(obj, b)
            %ISIPNSHYPERPLANE IPNS flat of grade 1.
            tf = b.SubspaceDimensions == 1 && obj.isEiContractionZero(b) && ~obj.isEiWedgeZero(b);
        end

        function tf = isIpnsFlat(obj, b)
            %ISIPNSFLAT inf _| X = 0 and inf ^ X ~= 0.
            tf = obj.isEiContractionZero(b) && ~obj.isEiWedgeZero(b);
        end

        function tf = isIpnsTangent(obj, b)
            %ISIPNSTANGENT Same as isTangent.
            tf = obj.isTangent(b);
        end

        function tf = isIpnsHyperSphere(obj, b)
            %ISIPNSHYPERSPHERE IPNS round of grade 1.
            tf = b.SubspaceDimensions == 1 && obj.isRound(b);
        end

        function tf = isIpnsPointOrHyperSphere(obj, b)
            %ISIPNSPOINTORHYPERSPHERE IPNS round or tangent of grade 1.
            tf = b.SubspaceDimensions == 1 && ~obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b);
        end

        function tf = isIpnsRound(obj, b)
            %ISIPNSROUND Same as isRound.
            tf = obj.isRound(b);
        end

        function tf = isIpnsRoundOrTangent(obj, b)
            %ISIPNSROUNDORTANGENT inf ^ X ~= 0 and inf _| X ~= 0.
            tf = ~obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b);
        end

        function tf = isHyperPlane(obj, b)
            %ISHYPERPLANE IPNS hyperplane (grade 1, inf _| X = 0, inf ^ X ~= 0) or OPNS hyperplane (grade n + 1, the reverse).
            k = b.SubspaceDimensions;
            if k == 1
                tf = obj.isEiContractionZero(b) && ~obj.isEiWedgeZero(b);
                return;
            end
            if k == obj.Dim - 1
                tf = obj.isEiWedgeZero(b) && ~obj.isEiContractionZero(b);
                return;
            end
            tf = false;
        end

        function kind = getOpnsBladeKind(obj, b)
            %GETOPNSBLADEKIND Kind (nuga.geometry.CGaBladeKind) of an OPNS blade.
            wz = obj.isEiWedgeZero(b);
            cz = obj.isEiContractionZero(b);
            if wz && cz
                kind = nuga.geometry.CGaBladeKind.DIRECTION;
                return;
            end
            if wz
                kind = nuga.geometry.CGaBladeKind.FLAT;
                return;
            end
            if cz
                error('nuga:RuntimeError', ['Unknown OPNS blade kind: ' char(8734) char(8971) 'X = 0 but ' ...
                    char(8734) char(8743) 'X ' char(8800) ' 0 (this is an IPNS flat).']);
            end
            if obj.isNullBlade(b)
                kind = nuga.geometry.CGaBladeKind.TANGENT;
            else
                kind = nuga.geometry.CGaBladeKind.ROUND;
            end
        end

        function kind = getIpnsBladeKind(obj, b)
            %GETIPNSBLADEKIND Kind (nuga.geometry.CGaBladeKind) of an IPNS blade.
            wz = obj.isEiWedgeZero(b);
            cz = obj.isEiContractionZero(b);
            if wz && cz
                kind = nuga.geometry.CGaBladeKind.DIRECTION;
                return;
            end
            if cz
                kind = nuga.geometry.CGaBladeKind.FLAT;
                return;
            end
            if wz
                error('nuga:RuntimeError', ['Unknown IPNS blade kind: ' char(8734) char(8743) 'X = 0 but ' ...
                    char(8734) char(8971) 'X ' char(8800) ' 0 (this is an OPNS flat).']);
            end
            if obj.isNullBlade(b)
                kind = nuga.geometry.CGaBladeKind.TANGENT;
            else
                kind = nuga.geometry.CGaBladeKind.ROUND;
            end
        end

        function kind = getBladeKind(obj, b)
            %GETBLADEKIND Kind of a blade read either as OPNS or IPNS (flats of both encodings are FLAT).
            wz = obj.isEiWedgeZero(b);
            cz = obj.isEiContractionZero(b);
            if wz && cz
                kind = nuga.geometry.CGaBladeKind.DIRECTION;
                return;
            end
            if wz ~= cz
                kind = nuga.geometry.CGaBladeKind.FLAT;
                return;
            end
            if obj.isNullBlade(b)
                kind = nuga.geometry.CGaBladeKind.TANGENT;
            else
                kind = nuga.geometry.CGaBladeKind.ROUND;
            end
        end

        % ------------------------------------------------------------------ is-same
        function tf = isSameOpnsDirection(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEOPNSDIRECTION Same decoded OPNS direction (defaults: normalizeAttitudes = false, tolerance = 1e-12).
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeOpnsDirection(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameOpnsFlat(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEOPNSFLAT Same decoded OPNS flat.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeOpnsFlat(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameOpnsTangent(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEOPNSTANGENT Same decoded OPNS tangent.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeOpnsTangent(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameOpnsRound(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEOPNSROUND Same decoded OPNS round.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeOpnsRound(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameOpnsBlade(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEOPNSBLADE Same decoded OPNS blade.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeOpnsBlade(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameIpnsDirection(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEIPNSDIRECTION Same decoded IPNS direction.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeIpnsDirection(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameIpnsFlat(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEIPNSFLAT Same decoded IPNS flat.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeIpnsFlat(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameIpnsTangent(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEIPNSTANGENT Same decoded IPNS tangent.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeIpnsTangent(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameIpnsRound(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEIPNSROUND Same decoded IPNS round.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeIpnsRound(x), b1, b2, normalizeAttitudes, tolerance);
        end

        function tf = isSameIpnsBlade(obj, b1, b2, normalizeAttitudes, tolerance)
            %ISSAMEIPNSBLADE Same decoded IPNS blade.
            if nargin < 4
                normalizeAttitudes = false;
            end
            if nargin < 5
                tolerance = nuga.geometry.CGaGeometricSpaceCore.DefaultTolerance;
            end
            tf = obj.isSame(@(x) obj.decodeIpnsBlade(x), b1, b2, normalizeAttitudes, tolerance);
        end

        % ------------------------------------------------------------------ blade decoders
        function c = decodeOpnsDirection(obj, b)
            %DECODEOPNSDIRECTION Components (attitude) of an OPNS direction.
            att = obj.getCgaEuclideanPart(obj.contractEo(b));
            if mod(att.SubspaceDimensions, 2) == 1
                att = att.negative();
            end
            c = obj.makeComponents('directionFromAttitude', att);
        end

        function c = decodeVgaDirection(obj, b)
            %DECODEVGADIRECTION Components of a blade read as a VGA direction (its Euclidean part).
            c = obj.makeComponents('directionFromAttitude', obj.getCgaEuclideanPart(b));
        end

        function c = decodeOpnsHyperPlane(obj, b, probePoint)
            %DECODEOPNSHYPERPLANE Components of an OPNS hyperplane (through its IPNS dual).
            if nargin < 3
                probePoint = [];
            end
            c = obj.decodeIpnsHyperPlane(b.gaDual(), probePoint);
        end

        function c = decodeOpnsFlat(obj, b, probePoint)
            %DECODEOPNSFLAT Components of an OPNS flat; the centre is the point nearest probePoint (default the origin).
            if nargin < 3
                probePoint = [];
            end
            cgaAtt = obj.contractEo(obj.contractEi(b));
            att = obj.getCgaEuclideanPart(cgaAtt);
            if mod(cgaAtt.Grade, 2) == 1
                att = att.negative();
            end
            if isempty(probePoint)
                q = obj.CgaEoVector;
            else
                q = obj.pointVector(probePoint);
            end
            v = double(b.projectVector(q));
            w = obj.eoCoefficient(v);
            center = obj.extractEuclideanPoint(v, w);
            c = obj.makeComponents('flatFromAttitude', att, center);
        end

        function c = decodeOpnsTangent(obj, b)
            %DECODEOPNSTANGENT Components of an OPNS tangent.
            ct = obj.contractEi(b);
            att = obj.getCgaEuclideanPart(ct);
            center = obj.decodeRound(b, false, true);
            c = obj.makeComponents('tangentFromAttitude', att, center);
        end

        function c = decodeOpnsHyperSphere(obj, b)
            %DECODEOPNSHYPERSPHERE Components of an OPNS hypersphere (through its IPNS dual).
            c = obj.decodeIpnsHyperSphere(b.gaDual());
        end

        function c = decodeOpnsRound(obj, b)
            %DECODEOPNSROUND Components of an OPNS round.
            ct = obj.contractEi(b);
            att = obj.getCgaEuclideanPart(ct);
            [center, sqR] = obj.decodeRound(b, false);
            c = obj.makeComponents('roundFromAttitude', att, center, sqR);
        end

        function c = decodeOpnsBlade(obj, b, probePoint)
            %DECODEOPNSBLADE Components of an OPNS blade of any kind.
            if nargin < 3
                probePoint = [];
            end
            kind = obj.getOpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    c = obj.decodeOpnsRound(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    c = obj.decodeOpnsTangent(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    c = obj.decodeOpnsFlat(b, probePoint);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    c = obj.decodeOpnsDirection(b);
                otherwise
                    error('nuga:ValueError', 'Invalid OPNS subspace kind.');
            end
        end

        function c = decodeIpnsDirection(obj, b)
            %DECODEIPNSDIRECTION Components (normal) of an IPNS direction.
            normal = obj.getCgaEuclideanPart(obj.contractEo(b));
            k = obj.EuclideanSpaceBase.Dimensions - normal.SubspaceDimensions;
            if mod(k, 2) == 1
                normal = normal.negative();
            end
            c = obj.makeComponents('directionFromNormal', normal);
        end

        function c = decodeIpnsHyperPlane(obj, b, probePoint)
            %DECODEIPNSHYPERPLANE Components of an IPNS hyperplane n + delta e_inf.
            if nargin < 3
                probePoint = [];
            end
            s = double(b.toVector());
            normal = obj.ipnsHyperPlaneVgaNormalCore(s);
            center = obj.ipnsHyperPlaneCenterCore(s, probePoint);
            c = obj.makeComponents('flatFromNormal', normal, center);
        end

        function c = decodeIpnsFlat(obj, b, probePoint)
            %DECODEIPNSFLAT Components of an IPNS flat; the centre is the point nearest probePoint (default the origin).
            if nargin < 3
                probePoint = [];
            end
            if b.SubspaceDimensions == 1
                c = obj.decodeIpnsHyperPlane(b, probePoint);
                return;
            end
            normal = obj.getCgaEuclideanPart(b);
            k = obj.EuclideanSpaceBase.Dimensions - normal.SubspaceDimensions;
            if mod(k, 2) == 0
                normal = normal.negative();
            end
            center = obj.decodeIpnsFlatCenter(b, probePoint);
            c = obj.makeComponents('flatFromNormal', normal, center);
        end

        function c = decodeIpnsTangent(obj, b)
            %DECODEIPNSTANGENT Components of an IPNS tangent.
            ct = obj.contractEi(b);
            n = obj.EuclideanSpaceBase.Dimensions;
            if bitand(n, 2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            normal = obj.getCgaEuclideanPart(ct.times(sgn * obj.ipw()));
            center = obj.decodeRound(b, false, true);
            c = obj.makeComponents('tangentFromNormal', normal, center);
        end

        function c = decodeIpnsRound(obj, b)
            %DECODEIPNSROUND Components of an IPNS round.
            ct = obj.contractEi(b);
            n = obj.EuclideanSpaceBase.Dimensions;
            sgn = double(bitand(n, 2) - 1);
            normal = obj.getCgaEuclideanPart(ct.times(sgn * obj.ipw()));
            [center, sqR] = obj.decodeRound(b, true);
            c = obj.makeComponents('roundFromNormal', normal, center, sqR);
        end

        function c = decodeIpnsBlade(obj, b, probePoint)
            %DECODEIPNSBLADE Components of an IPNS blade of any kind.
            if nargin < 3
                probePoint = [];
            end
            kind = obj.getIpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    c = obj.decodeIpnsRound(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    c = obj.decodeIpnsTangent(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    c = obj.decodeIpnsFlat(b, probePoint);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    c = obj.decodeIpnsDirection(b);
                otherwise
                    error('nuga:ValueError', 'Invalid IPNS subspace kind.');
            end
        end

        % ------------------------------------------------------------------ CGA-embedded attitudes
        function r = decodeOpnsDirectionCgaAttitude(obj, b)
            %DECODEOPNSDIRECTIONCGAATTITUDE Attitude of an OPNS direction as a CGA blade.
            a = obj.contractEo(b);
            if mod(a.SubspaceDimensions, 2) == 1
                r = a.negative();
            else
                r = a;
            end
        end

        function r = decodeOpnsHyperPlaneCgaAttitude(obj, b)
            %DECODEOPNSHYPERPLANECGAATTITUDE Attitude of an OPNS hyperplane as a CGA blade.
            r = obj.decodeIpnsHyperPlaneCgaAttitude(b.gaDual());
        end

        function r = decodeOpnsFlatCgaAttitude(obj, b)
            %DECODEOPNSFLATCGAATTITUDE Attitude of an OPNS flat as a CGA blade.
            a = obj.contractEo(obj.contractEi(b));
            if mod(a.Grade, 2) == 1
                r = a.negative();
            else
                r = a;
            end
        end

        function r = decodeOpnsTangentCgaAttitude(obj, b)
            %DECODEOPNSTANGENTCGAATTITUDE Attitude of an OPNS tangent as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeOpnsTangentVgaAttitude(b));
        end

        function r = decodeOpnsHyperSphereCgaAttitude(obj, b)
            %DECODEOPNSHYPERSPHERECGAATTITUDE Attitude of an OPNS hypersphere as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeOpnsHyperSphereVgaAttitude(b));
        end

        function r = decodeOpnsRoundCgaAttitude(obj, b)
            %DECODEOPNSROUNDCGAATTITUDE Attitude of an OPNS round as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeOpnsRoundVgaAttitude(b));
        end

        function r = decodeOpnsBladeCgaAttitude(obj, b)
            %DECODEOPNSBLADECGAATTITUDE Attitude of an OPNS blade as a CGA blade (decoder of its kind).
            switch obj.getOpnsBladeKind(b)
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeOpnsRoundCgaAttitude(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    r = obj.decodeOpnsTangentCgaAttitude(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    r = obj.decodeOpnsFlatCgaAttitude(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    r = obj.decodeOpnsDirectionCgaAttitude(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined OPNS subspace kind.');
            end
        end

        function r = decodeIpnsDirectionCgaAttitude(obj, b)
            %DECODEIPNSDIRECTIONCGAATTITUDE Attitude of an IPNS direction as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeIpnsDirectionVgaAttitude(b));
        end

        function r = decodeIpnsHyperPlaneCgaAttitude(obj, b)
            %DECODEIPNSHYPERPLANECGAATTITUDE Attitude of an IPNS hyperplane as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeIpnsHyperPlaneVgaAttitude(b));
        end

        function r = decodeIpnsFlatCgaAttitude(obj, b)
            %DECODEIPNSFLATCGAATTITUDE Attitude of an IPNS flat as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeIpnsFlatVgaAttitude(b));
        end

        function r = decodeIpnsTangentCgaAttitude(obj, b)
            %DECODEIPNSTANGENTCGAATTITUDE Attitude of an IPNS tangent as a CGA blade.
            if b.SubspaceDimensions == 1
                s = double(b.toVector());
                r = obj.euclideanPseudoscalar(-(obj.eoCoefficient(s)));
                return;
            end
            normal = obj.getCgaEuclideanPart(obj.contractEi(b).times(obj.ipw()));
            if bitand(obj.EuclideanSpaceBase.Dimensions, 2) == 0
                normal = normal.negative();
            end
            r = obj.euclideanSubspace(normal.gaUndual());
        end

        function r = decodeIpnsHyperSphereCgaAttitude(obj, b)
            %DECODEIPNSHYPERSPHERECGAATTITUDE Attitude of an IPNS hypersphere as a CGA blade (signed pseudoscalar).
            w = obj.Space.innerProduct(obj.CgaEiNegVector, b.toVector());
            r = obj.euclideanPseudoscalar(-w);
        end

        function r = decodeIpnsRoundCgaAttitude(obj, b)
            %DECODEIPNSROUNDCGAATTITUDE Attitude of an IPNS round as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeIpnsRoundVgaAttitude(b));
        end

        function r = decodeIpnsBladeCgaAttitude(obj, b)
            %DECODEIPNSBLADECGAATTITUDE Attitude of an IPNS blade of any kind as a CGA blade.
            kind = obj.getIpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeIpnsRoundCgaAttitude(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    r = obj.decodeIpnsTangentCgaAttitude(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    r = obj.decodeIpnsFlatCgaAttitude(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    r = obj.decodeIpnsDirectionCgaAttitude(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined IPNS subspace kind.');
            end
        end

        % ------------------------------------------------------------------ VGA attitudes
        function r = decodeOpnsDirectionVgaAttitude(obj, b)
            %DECODEOPNSDIRECTIONVGAATTITUDE Euclidean attitude of an OPNS direction.
            att = obj.getCgaEuclideanPart(obj.contractEo(b));
            if mod(att.SubspaceDimensions, 2) == 1
                r = att.negative();
            else
                r = att;
            end
        end

        function r = decodeOpnsHyperPlaneVgaAttitude(obj, b)
            %DECODEOPNSHYPERPLANEVGAATTITUDE Euclidean attitude of an OPNS hyperplane.
            r = obj.decodeIpnsHyperPlaneVgaAttitude(b.gaDual());
        end

        function r = decodeOpnsFlatVgaAttitude(obj, b)
            %DECODEOPNSFLATVGAATTITUDE Euclidean attitude of an OPNS flat.
            cgaAtt = obj.contractEo(obj.contractEi(b));
            att = obj.getCgaEuclideanPart(cgaAtt);
            if mod(cgaAtt.Grade, 2) == 1
                r = att.negative();
            else
                r = att;
            end
        end

        function r = decodeOpnsTangentVgaAttitude(obj, b)
            %DECODEOPNSTANGENTVGAATTITUDE Euclidean attitude of an OPNS tangent.
            if b.SubspaceDimensions == obj.Dim - 1
                s = double(b.gaUndual().toVector());
                w = obj.eoCoefficient(s);
                sgn = double(bitand(obj.EuclideanSpaceBase.Dimensions, 2) - 1);
                r = obj.EuclideanSpaceBase.pseudoscalar(sgn * w);
                return;
            end
            r = obj.getCgaEuclideanPart(obj.contractEi(b));
        end

        function r = decodeOpnsHyperSphereVgaAttitude(obj, b)
            %DECODEOPNSHYPERSPHEREVGAATTITUDE Euclidean attitude of an OPNS hypersphere.
            r = obj.getCgaEuclideanPart(obj.contractEi(b));
        end

        function r = decodeOpnsRoundVgaAttitude(obj, b)
            %DECODEOPNSROUNDVGAATTITUDE Euclidean attitude of an OPNS round.
            r = obj.getCgaEuclideanPart(obj.contractEi(b));
        end

        function r = decodeOpnsBladeVgaAttitude(obj, b)
            %DECODEOPNSBLADEVGAATTITUDE Euclidean attitude of an OPNS blade of any kind.
            kind = obj.getOpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeOpnsRoundVgaAttitude(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    r = obj.decodeOpnsTangentVgaAttitude(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    r = obj.decodeOpnsFlatVgaAttitude(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    r = obj.decodeOpnsDirectionVgaAttitude(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined OPNS subspace kind.');
            end
        end

        function r = decodeIpnsDirectionVgaAttitude(obj, b)
            %DECODEIPNSDIRECTIONVGAATTITUDE Euclidean attitude of an IPNS direction.
            r = obj.decodeIpnsDirectionVgaNormal(b).gaUndual();
        end

        function r = decodeIpnsHyperPlaneVgaAttitude(obj, b)
            %DECODEIPNSHYPERPLANEVGAATTITUDE The (n-1)-blade dual to the normal.
            r = obj.ipnsHyperPlaneVgaNormalCore(double(b.toVector())).gaUndual();
        end

        function r = decodeIpnsFlatVgaAttitude(obj, b)
            %DECODEIPNSFLATVGAATTITUDE Euclidean attitude of an IPNS flat.
            r = obj.decodeIpnsFlatVgaNormal(b).gaUndual();
        end

        function r = decodeIpnsTangentVgaAttitude(obj, b)
            %DECODEIPNSTANGENTVGAATTITUDE Euclidean attitude of an IPNS tangent.
            if b.SubspaceDimensions == 1
                s = double(b.toVector());
                r = obj.EuclideanSpaceBase.pseudoscalar(-(obj.eoCoefficient(s)));
                return;
            end
            normal = obj.getCgaEuclideanPart(obj.contractEi(b).times(obj.ipw()));
            if bitand(obj.EuclideanSpaceBase.Dimensions, 2) == 0
                normal = normal.negative();
            end
            r = normal.gaUndual();
        end

        function r = decodeIpnsHyperSphereVgaAttitude(obj, b)
            %DECODEIPNSHYPERSPHEREVGAATTITUDE Euclidean attitude of an IPNS hypersphere (signed pseudoscalar).
            w = obj.Space.innerProduct(obj.CgaEiNegVector, b.toVector());
            r = obj.EuclideanSpaceBase.pseudoscalar(-w);
        end

        function r = decodeIpnsRoundVgaAttitude(obj, b)
            %DECODEIPNSROUNDVGAATTITUDE Euclidean attitude of an IPNS round.
            r = obj.decodeIpnsRoundVgaNormal(b).gaUndual();
        end

        function r = decodeIpnsBladeVgaAttitude(obj, b)
            %DECODEIPNSBLADEVGAATTITUDE Euclidean attitude of an IPNS blade of any kind.
            kind = obj.getIpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeIpnsRoundVgaAttitude(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    r = obj.decodeIpnsTangentVgaAttitude(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    r = obj.decodeIpnsFlatVgaAttitude(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    r = obj.decodeIpnsDirectionVgaAttitude(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined IPNS subspace kind.');
            end
        end

        % ------------------------------------------------------------------ CGA-embedded normals
        function r = decodeOpnsDirectionCgaNormal(obj, b)
            %DECODEOPNSDIRECTIONCGANORMAL Normal of an OPNS direction as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeOpnsDirectionVgaNormal(b));
        end

        function r = decodeOpnsHyperPlaneCgaNormal(obj, b)
            %DECODEOPNSHYPERPLANECGANORMAL Normal of an OPNS hyperplane as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeOpnsHyperPlaneVgaNormal(b));
        end

        function r = decodeOpnsFlatCgaNormal(obj, b)
            %DECODEOPNSFLATCGANORMAL Normal of an OPNS flat as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeOpnsFlatVgaNormal(b));
        end

        function r = decodeOpnsTangentCgaNormal(obj, b)
            %DECODEOPNSTANGENTCGANORMAL Normal of an OPNS tangent as a CGA blade.
            if b.SubspaceDimensions == obj.Dim - 1
                s = double(b.gaUndual().toVector());
                w = obj.eoCoefficient(s);
                sgn = double(bitand(obj.EuclideanSpaceBase.Dimensions, 2) - 1);
                r = obj.Space.scalar(sgn * w);
                return;
            end
            r = obj.euclideanSubspace(obj.getCgaEuclideanPart(obj.contractEi(b)).gaDual());
        end

        function r = decodeOpnsHyperSphereCgaNormal(obj, b)
            %DECODEOPNSHYPERSPHERECGANORMAL Normal of an OPNS hypersphere as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeOpnsHyperSphereVgaNormal(b));
        end

        function r = decodeOpnsRoundCgaNormal(obj, b)
            %DECODEOPNSROUNDCGANORMAL Normal of an OPNS round as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeOpnsRoundVgaNormal(b));
        end

        function r = decodeOpnsBladeCgaNormal(obj, b)
            %DECODEOPNSBLADECGANORMAL Normal of an OPNS blade of any kind as a CGA blade.
            kind = obj.getOpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeOpnsRoundCgaNormal(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    r = obj.decodeOpnsTangentCgaNormal(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    r = obj.decodeOpnsFlatCgaNormal(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    r = obj.decodeOpnsDirectionCgaNormal(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined OPNS subspace kind.');
            end
        end

        function r = decodeIpnsDirectionCgaNormal(obj, b)
            %DECODEIPNSDIRECTIONCGANORMAL Normal of an IPNS direction as a CGA blade.
            a = obj.contractEo(b);
            k = obj.EuclideanSpaceBase.Dimensions - a.SubspaceDimensions;
            if mod(k, 2) == 1
                r = a.negative();
            else
                r = a;
            end
        end

        function r = decodeIpnsHyperPlaneCgaNormal(obj, b)
            %DECODEIPNSHYPERPLANECGANORMAL Normal of an IPNS hyperplane as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeIpnsHyperPlaneVgaNormal(b));
        end

        function r = decodeIpnsFlatCgaNormal(obj, b)
            %DECODEIPNSFLATCGANORMAL Normal of an IPNS flat as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeIpnsFlatVgaNormal(b));
        end

        function r = decodeIpnsTangentCgaNormal(obj, b)
            %DECODEIPNSTANGENTCGANORMAL Normal of an IPNS tangent as a CGA blade.
            if b.SubspaceDimensions == 1
                s = double(b.toVector());
                r = obj.Space.scalar(-(obj.eoCoefficient(s)));
                return;
            end
            normal = obj.getCgaEuclideanPart(obj.contractEi(b).times(obj.ipw()));
            if bitand(obj.EuclideanSpaceBase.Dimensions, 2) == 0
                normal = normal.negative();
            end
            r = obj.euclideanSubspace(normal);
        end

        function r = decodeIpnsHyperSphereCgaNormal(obj, b)
            %DECODEIPNSHYPERSPHERECGANORMAL Normal of an IPNS hypersphere as a CGA scalar.
            w = obj.Space.innerProduct(obj.CgaEiNegVector, b.toVector());
            r = obj.Space.scalar(-w);
        end

        function r = decodeIpnsRoundCgaNormal(obj, b)
            %DECODEIPNSROUNDCGANORMAL Normal of an IPNS round as a CGA blade.
            r = obj.euclideanSubspace(obj.decodeIpnsRoundVgaNormal(b));
        end

        function r = decodeIpnsBladeCgaNormal(obj, b)
            %DECODEIPNSBLADECGANORMAL Normal of an IPNS blade of any kind as a CGA blade.
            kind = obj.getIpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeIpnsRoundCgaNormal(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    r = obj.decodeIpnsTangentCgaNormal(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    r = obj.decodeIpnsFlatCgaNormal(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    r = obj.decodeIpnsDirectionCgaNormal(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined IPNS subspace kind.');
            end
        end

        % ------------------------------------------------------------------ VGA normals
        function r = decodeOpnsDirectionVgaNormal(obj, b)
            %DECODEOPNSDIRECTIONVGANORMAL Euclidean normal of an OPNS direction.
            r = obj.decodeOpnsDirectionVgaAttitude(b).gaDual();
        end

        function r = decodeOpnsHyperPlaneVgaNormal(obj, b)
            %DECODEOPNSHYPERPLANEVGANORMAL Euclidean normal of an OPNS hyperplane.
            r = obj.decodeIpnsHyperPlaneVgaNormal(b.gaDual());
        end

        function r = decodeOpnsFlatVgaNormal(obj, b)
            %DECODEOPNSFLATVGANORMAL Euclidean normal of an OPNS flat.
            r = obj.decodeOpnsFlatVgaAttitude(b).gaDual();
        end

        function r = decodeOpnsTangentVgaNormal(obj, b)
            %DECODEOPNSTANGENTVGANORMAL Euclidean normal of an OPNS tangent.
            if b.SubspaceDimensions == obj.Dim - 1
                s = double(b.gaUndual().toVector());
                w = obj.eoCoefficient(s);
                sgn = double(bitand(obj.EuclideanSpaceBase.Dimensions, 2) - 1);
                r = obj.EuclideanSpaceBase.scalar(sgn * w);
                return;
            end
            r = obj.getCgaEuclideanPart(obj.contractEi(b)).gaDual();
        end

        function r = decodeOpnsHyperSphereVgaNormal(obj, b)
            %DECODEOPNSHYPERSPHEREVGANORMAL Euclidean normal of an OPNS hypersphere.
            r = obj.decodeIpnsHyperSphereVgaNormal(b.gaDual());
        end

        function r = decodeOpnsRoundVgaNormal(obj, b)
            %DECODEOPNSROUNDVGANORMAL Euclidean normal of an OPNS round.
            r = obj.decodeOpnsRoundVgaAttitude(b).gaDual();
        end

        function r = decodeOpnsBladeVgaNormal(obj, b)
            %DECODEOPNSBLADEVGANORMAL Euclidean normal of an OPNS blade of any kind.
            kind = obj.getOpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeOpnsRoundVgaNormal(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    r = obj.decodeOpnsTangentVgaNormal(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    r = obj.decodeOpnsFlatVgaNormal(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    r = obj.decodeOpnsDirectionVgaNormal(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined OPNS subspace kind.');
            end
        end

        function r = decodeIpnsDirectionVgaNormal(obj, b)
            %DECODEIPNSDIRECTIONVGANORMAL Euclidean normal of an IPNS direction.
            normal = obj.getCgaEuclideanPart(obj.contractEo(b));
            k = obj.EuclideanSpaceBase.Dimensions - normal.SubspaceDimensions;
            if mod(k, 2) == 1
                r = normal.negative();
            else
                r = normal;
            end
        end

        function r = decodeIpnsHyperPlaneVgaNormal(obj, b)
            %DECODEIPNSHYPERPLANEVGANORMAL Euclidean normal of an IPNS hyperplane.
            r = obj.ipnsHyperPlaneVgaNormalCore(double(b.toVector()));
        end

        function r = decodeIpnsFlatVgaNormal(obj, b)
            %DECODEIPNSFLATVGANORMAL Euclidean normal of an IPNS flat.
            normal = obj.getCgaEuclideanPart(b);
            k = obj.EuclideanSpaceBase.Dimensions - normal.SubspaceDimensions;
            if mod(k, 2) == 0
                r = normal.negative();
            else
                r = normal;
            end
        end

        function r = decodeIpnsTangentVgaNormal(obj, b)
            %DECODEIPNSTANGENTVGANORMAL Euclidean normal of an IPNS tangent.
            if b.SubspaceDimensions == 1
                s = double(b.toVector());
                r = obj.EuclideanSpaceBase.scalar(-(obj.eoCoefficient(s)));
                return;
            end
            normal = obj.getCgaEuclideanPart(obj.contractEi(b).times(obj.ipw()));
            if bitand(obj.EuclideanSpaceBase.Dimensions, 2) == 0
                normal = normal.negative();
            end
            r = normal;
        end

        function r = decodeIpnsHyperSphereVgaNormal(obj, b)
            %DECODEIPNSHYPERSPHEREVGANORMAL Euclidean normal of an IPNS hypersphere (a scalar).
            w = obj.Space.innerProduct(obj.CgaEiNegVector, b.toVector());
            r = obj.EuclideanSpaceBase.scalar(-w);
        end

        function r = decodeIpnsRoundVgaNormal(obj, b)
            %DECODEIPNSROUNDVGANORMAL Euclidean normal of an IPNS round.
            sgn = double(bitand(obj.EuclideanSpaceBase.Dimensions, 2) - 1);
            r = obj.getCgaEuclideanPart(obj.contractEi(b).times(sgn * obj.ipw()));
        end

        function r = decodeIpnsBladeVgaNormal(obj, b)
            %DECODEIPNSBLADEVGANORMAL Euclidean normal of an IPNS blade of any kind.
            kind = obj.getIpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeIpnsRoundVgaNormal(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    r = obj.decodeIpnsTangentVgaNormal(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    r = obj.decodeIpnsFlatVgaNormal(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    r = obj.decodeIpnsDirectionVgaNormal(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined IPNS subspace kind.');
            end
        end

        % ------------------------------------------------------------------ weights
        function w = decodeOpnsDirectionWeight(obj, b)
            %DECODEOPNSDIRECTIONWEIGHT Weight |(-e_o) _| X| of an OPNS direction.
            w = obj.contractEo(b).magnitude();
        end

        function w = decodeOpnsHyperPlaneWeight(obj, b)
            %DECODEOPNSHYPERPLANEWEIGHT Weight of an OPNS hyperplane (through its IPNS dual).
            w = obj.decodeIpnsHyperPlaneWeight(b.gaDual());
        end

        function w = decodeOpnsFlatWeight(obj, b)
            %DECODEOPNSFLATWEIGHT Weight of an OPNS flat.
            w = obj.contractEo(obj.contractEi(b)).magnitude();
        end

        function w = decodeOpnsTangentWeight(obj, b)
            %DECODEOPNSTANGENTWEIGHT Weight |(-e_inf) _| X| of an OPNS tangent.
            w = obj.contractEi(b).magnitude();
        end

        function w = decodeOpnsHyperSphereWeight(obj, b)
            %DECODEOPNSHYPERSPHEREWEIGHT Weight of an OPNS hypersphere.
            w = obj.contractEi(b).magnitude();
        end

        function w = decodeOpnsRoundWeight(obj, b)
            %DECODEOPNSROUNDWEIGHT Weight of an OPNS round.
            w = obj.contractEi(b).magnitude();
        end

        function w = decodeOpnsBladeWeight(obj, b)
            %DECODEOPNSBLADEWEIGHT Weight of an OPNS blade of any kind.
            kind = obj.getOpnsBladeKind(b);
            switch kind
                case {nuga.geometry.CGaBladeKind.ROUND, nuga.geometry.CGaBladeKind.TANGENT}
                    w = obj.contractEi(b).magnitude();
                case nuga.geometry.CGaBladeKind.FLAT
                    w = obj.contractEo(obj.contractEi(b)).magnitude();
                case nuga.geometry.CGaBladeKind.DIRECTION
                    w = obj.contractEo(b).magnitude();
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined OPNS subspace kind.');
            end
        end

        function w = decodeIpnsDirectionWeight(obj, b)
            %DECODEIPNSDIRECTIONWEIGHT Weight of an IPNS direction.
            w = obj.contractEo(b).magnitude();
        end

        function w = decodeIpnsHyperPlaneWeight(obj, b)
            %DECODEIPNSHYPERPLANEWEIGHT |n| of pi = n + delta e_inf.
            w = obj.euclideanNormOfVector(b);
        end

        function w = decodeIpnsFlatWeight(obj, b)
            %DECODEIPNSFLATWEIGHT Weight of an IPNS flat.
            if b.SubspaceDimensions == 1
                w = obj.euclideanNormOfVector(b);
                return;
            end
            w = obj.getCgaEuclideanPart(b).magnitude();
        end

        function w = decodeIpnsTangentWeight(obj, b)
            %DECODEIPNSTANGENTWEIGHT Weight of an IPNS tangent.
            w = obj.contractEi(b).magnitude();
        end

        function w = decodeIpnsHyperSphereWeight(obj, b) %#ok<INUSL>
            %DECODEIPNSHYPERSPHEREWEIGHT |e_o coefficient| of an IPNS hypersphere.
            w = abs(b.getCgaVectorEoScalar());
        end

        function w = decodeIpnsRoundWeight(obj, b)
            %DECODEIPNSROUNDWEIGHT Weight of an IPNS round.
            w = obj.contractEi(b).magnitude();
        end

        function w = decodeIpnsBladeWeight(obj, b)
            %DECODEIPNSBLADEWEIGHT Weight of an IPNS blade of any kind.
            kind = obj.getIpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    w = obj.decodeIpnsRoundWeight(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    w = obj.decodeIpnsTangentWeight(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    w = obj.decodeIpnsFlatWeight(b);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    w = obj.decodeIpnsDirectionWeight(b);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined IPNS subspace kind.');
            end
        end

        function w = decodeDirectionWeight(obj, b)
            %DECODEDIRECTIONWEIGHT Weight of a direction.
            w = obj.contractEo(b).magnitude();
        end

        function w = decodeFlatWeight(obj, b)
            %DECODEFLATWEIGHT Weight of an OPNS or IPNS flat.
            wz = obj.isEiWedgeZero(b);
            cz = obj.isEiContractionZero(b);
            if wz && ~cz
                w = obj.decodeOpnsFlatWeight(b);
                return;
            end
            if ~wz && cz
                w = obj.decodeIpnsFlatWeight(b);
                return;
            end
            error('nuga:RuntimeError', 'The CGA blade is not a flat!');
        end

        function w = decodeTangentWeight(obj, b)
            %DECODETANGENTWEIGHT Weight of a tangent.
            w = obj.contractEi(b).magnitude();
        end

        function w = decodeRoundWeight(obj, b)
            %DECODEROUNDWEIGHT Weight of a round.
            w = obj.contractEi(b).magnitude();
        end

        function w = decodeBladeWeight(obj, b)
            %DECODEBLADEWEIGHT Weight of a blade of any kind (OPNS or IPNS flats told apart by the invariants).
            wz = obj.isEiWedgeZero(b);
            cz = obj.isEiContractionZero(b);
            if wz && cz
                w = obj.contractEo(b).magnitude();
                return;
            end
            if wz && ~cz
                w = obj.contractEo(obj.contractEi(b)).magnitude();
                return;
            end
            if ~wz && cz
                w = obj.getCgaEuclideanPart(b).magnitude();
                return;
            end
            w = obj.contractEi(b).magnitude();
        end

        % ------------------------------------------------------------------ centers
        function c = decodeOpnsHyperPlaneCenter(obj, b, probePoint)
            %DECODEOPNSHYPERPLANECENTER Point of an OPNS hyperplane nearest probePoint (default the origin).
            if nargin < 3
                probePoint = [];
            end
            c = obj.decodeIpnsHyperPlaneCenter(b.gaDual(), probePoint);
        end

        function c = decodeOpnsFlatCenter(obj, b, probePoint)
            %DECODEOPNSFLATCENTER Point of an OPNS flat nearest probePoint (default the origin).
            if nargin < 3
                probePoint = [];
            end
            if isempty(probePoint)
                q = obj.CgaEoVector;
            else
                q = obj.pointVector(probePoint);
            end
            v = double(b.projectVector(q));
            c = obj.extractEuclideanPoint(v, obj.eoCoefficient(v));
        end

        function c = decodeOpnsTangentCenter(obj, b)
            %DECODEOPNSTANGENTCENTER Centre of an OPNS tangent.
            c = obj.decodeRound(b, false, true);
        end

        function c = decodeOpnsHyperSphereCenter(obj, b)
            %DECODEOPNSHYPERSPHERECENTER Centre of an OPNS hypersphere.
            c = obj.decodeIpnsHyperSphereCenter(b.gaDual());
        end

        function c = decodeOpnsRoundCenter(obj, b)
            %DECODEOPNSROUNDCENTER Centre of an OPNS round.
            c = obj.decodeRound(b);
        end

        function c = decodeOpnsBladeCenter(obj, b, probePoint)
            %DECODEOPNSBLADECENTER Centre of an OPNS blade of any kind (the origin for a direction).
            if nargin < 3
                probePoint = [];
            end
            kind = obj.getOpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    c = obj.decodeOpnsRoundCenter(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    c = obj.decodeOpnsTangentCenter(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    c = obj.decodeOpnsFlatCenter(b, probePoint);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    c = zeros(obj.EuclideanSpaceBase.Dimensions, 1);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined OPNS subspace kind.');
            end
        end

        function c = decodeIpnsHyperPlaneCenter(obj, b, probePoint)
            %DECODEIPNSHYPERPLANECENTER Point of an IPNS hyperplane nearest probePoint (default the origin).
            if nargin < 3
                probePoint = [];
            end
            c = obj.ipnsHyperPlaneCenterCore(double(b.toVector()), probePoint);
        end

        function c = decodeIpnsFlatCenter(obj, b, probePoint)
            %DECODEIPNSFLATCENTER Point of an IPNS flat nearest probePoint (default the origin).
            if nargin < 3
                probePoint = [];
            end
            if b.SubspaceDimensions == 1
                c = obj.ipnsHyperPlaneCenterCore(double(b.toVector()), probePoint);
                return;
            end
            if isempty(probePoint)
                q = obj.CgaEoVector;
            else
                q = obj.pointVector(probePoint);
            end
            v = double(b.rejectVector(q));
            c = obj.extractEuclideanPoint(v, obj.eoCoefficient(v));
        end

        function c = decodeIpnsTangentCenter(obj, b)
            %DECODEIPNSTANGENTCENTER Centre of an IPNS tangent.
            c = obj.decodeRound(b, false, true);
        end

        function c = decodeIpnsRoundCenter(obj, b)
            %DECODEIPNSROUNDCENTER Centre of an IPNS round.
            c = obj.decodeRound(b);
        end

        function c = decodeIpnsBladeCenter(obj, b, probePoint)
            %DECODEIPNSBLADECENTER Centre of an IPNS blade of any kind (the origin for a direction).
            if nargin < 3
                probePoint = [];
            end
            kind = obj.getIpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    c = obj.decodeIpnsRoundCenter(b);
                case nuga.geometry.CGaBladeKind.TANGENT
                    c = obj.decodeIpnsTangentCenter(b);
                case nuga.geometry.CGaBladeKind.FLAT
                    c = obj.decodeIpnsFlatCenter(b, probePoint);
                case nuga.geometry.CGaBladeKind.DIRECTION
                    c = zeros(obj.EuclideanSpaceBase.Dimensions, 1);
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined IPNS subspace kind.');
            end
        end

        function r = decodeOpnsHyperSphereWeightAndCenter(obj, b)
            %DECODEOPNSHYPERSPHEREWEIGHTANDCENTER Struct (Weight, Center) of an OPNS hypersphere.
            r = obj.decodeIpnsHyperSphereWeightAndCenter(b.gaDual());
        end

        function r = decodeOpnsHyperSphereCenterAndSquaredRadius(obj, b)
            %DECODEOPNSHYPERSPHERECENTERANDSQUAREDRADIUS Struct (Center, SquaredRadius) of an OPNS hypersphere.
            r = obj.decodeIpnsHyperSphereCenterAndSquaredRadius(b.gaDual());
        end

        function r = decodeOpnsRoundCenterAndSquaredRadius(obj, b)
            %DECODEOPNSROUNDCENTERANDSQUAREDRADIUS Struct (Center, SquaredRadius) of an OPNS round.
            [center, sqR] = obj.decodeRound(b, false);
            r = nuga.geometry.CGaGeometricSpaceCore.centerAndSquaredRadius(center, sqR);
        end

        function r = decodeIpnsRoundCenterAndSquaredRadius(obj, b)
            %DECODEIPNSROUNDCENTERANDSQUAREDRADIUS Struct (Center, SquaredRadius) of an IPNS round.
            [center, sqR] = obj.decodeRound(b, true);
            r = nuga.geometry.CGaGeometricSpaceCore.centerAndSquaredRadius(center, sqR);
        end

        % ------------------------------------------------------------------ radii
        function r = decodeOpnsHyperSphereSquaredRadius(obj, b)
            %DECODEOPNSHYPERSPHERESQUAREDRADIUS Squared radius of an OPNS hypersphere.
            r = obj.decodeIpnsHyperSphereSquaredRadius(b.gaDual());
        end

        function r = decodeOpnsRoundSquaredRadius(obj, b)
            %DECODEOPNSROUNDSQUAREDRADIUS Squared radius of an OPNS round.
            [~, r] = obj.decodeRound(b, false);
        end

        function r = decodeOpnsBladeSquaredRadius(obj, b)
            %DECODEOPNSBLADESQUAREDRADIUS Squared radius of an OPNS blade (0 unless it is a round).
            kind = obj.getOpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeOpnsRoundSquaredRadius(b);
                case {nuga.geometry.CGaBladeKind.TANGENT, nuga.geometry.CGaBladeKind.FLAT, ...
                        nuga.geometry.CGaBladeKind.DIRECTION}
                    r = 0.0;
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined OPNS subspace kind.');
            end
        end

        function r = decodeIpnsRoundSquaredRadius(obj, b)
            %DECODEIPNSROUNDSQUAREDRADIUS Squared radius of an IPNS round.
            [~, r] = obj.decodeRound(b, true);
        end

        function r = decodeIpnsBladeSquaredRadius(obj, b)
            %DECODEIPNSBLADESQUAREDRADIUS Squared radius of an IPNS blade (0 unless it is a round).
            kind = obj.getIpnsBladeKind(b);
            switch kind
                case nuga.geometry.CGaBladeKind.ROUND
                    r = obj.decodeIpnsRoundSquaredRadius(b);
                case {nuga.geometry.CGaBladeKind.TANGENT, nuga.geometry.CGaBladeKind.FLAT, ...
                        nuga.geometry.CGaBladeKind.DIRECTION}
                    r = 0.0;
                otherwise
                    error('nuga:ValueError', 'Invalid or undefined IPNS subspace kind.');
            end
        end

        % ------------------------------------------------------------------ distances and containment
        function tf = opnsFlatContainsPoint(obj, b, point)
            %OPNSFLATCONTAINSPOINT Distance of the point to the OPNS flat within the geometric tolerance.
            tf = abs(obj.opnsFlatDistanceToPoint(b, point)) <= obj.Tolerances.Geometric;
        end

        function tf = opnsRoundContainsPoint(obj, b, point)
            %OPNSROUNDCONTAINSPOINT Distance of the point to the OPNS round within the (radius-scaled) tolerance.
            radius = sqrt(abs(obj.decodeOpnsRoundSquaredRadius(b)));
            tf = abs(obj.opnsRoundDistanceToPoint(b, point)) <= obj.Tolerances.Geometric * max(1.0, radius);
        end

        function tf = ipnsFlatContainsPoint(obj, b, point)
            %IPNSFLATCONTAINSPOINT The conformal point is metric-orthogonal to the IPNS flat.
            tf = obj.isPointMetricOrthogonalTo(b, point);
        end

        function tf = ipnsRoundContainsPoint(obj, b, point)
            %IPNSROUNDCONTAINSPOINT The conformal point is metric-orthogonal to the IPNS round.
            tf = obj.isPointMetricOrthogonalTo(b, point);
        end

        function d = opnsFlatDistanceToPoint(obj, b, point)
            %OPNSFLATDISTANCETOPOINT Euclidean distance from a point to an OPNS flat.
            p = nuga.geometry.Vectors.vec(point);
            d = norm(nuga.geometry.CGaGeometricSpaceCore.npSubtract(p, obj.decodeOpnsFlatCenter(b, p)));
        end

        function d = opnsTangentDistanceToPoint(obj, b, point)
            %OPNSTANGENTDISTANCETOPOINT Euclidean distance from a point to the centre of an OPNS tangent.
            p = nuga.geometry.Vectors.vec(point);
            d = norm(nuga.geometry.CGaGeometricSpaceCore.npSubtract(p, obj.decodeOpnsTangentCenter(b)));
        end

        function d = opnsRoundDistanceToPoint(obj, b, point)
            %OPNSROUNDDISTANCETOPOINT Euclidean distance from a point to an OPNS round (its real carrier).
            cs = obj.decodeOpnsRoundCenterAndSquaredRadius(b);
            center = cs.Center;
            sqR = cs.SquaredRadius;
            if sqR > 0.0
                radius = sqrt(sqR);
            else
                radius = 0.0;
            end
            att = obj.decodeOpnsRoundVgaAttitude(b);
            v = nuga.geometry.CGaGeometricSpaceCore.npSubtract(nuga.geometry.Vectors.vec(point), center);
            vPar = double(att.projectVector(v));
            vPerpSq = 0.0;
            for i = 1:numel(v)
                dd = v(i) - vPar(i);
                vPerpSq = vPerpSq + dd * dd;
            end
            toBoundary = norm(vPar) - radius;
            d = sqrt(vPerpSq + toBoundary * toBoundary);
        end

        function d = ipnsFlatDistanceToPoint(obj, b, point)
            %IPNSFLATDISTANCETOPOINT Euclidean distance from a point to an IPNS flat.
            p = nuga.geometry.Vectors.vec(point);
            d = norm(nuga.geometry.CGaGeometricSpaceCore.npSubtract(p, obj.decodeIpnsFlatCenter(b, p)));
        end

        function d = ipnsTangentDistanceToPoint(obj, b, point)
            %IPNSTANGENTDISTANCETOPOINT Euclidean distance from a point to the centre of an IPNS tangent.
            p = nuga.geometry.Vectors.vec(point);
            d = norm(nuga.geometry.CGaGeometricSpaceCore.npSubtract(p, obj.decodeIpnsTangentCenter(b)));
        end

        function d = ipnsRoundDistanceToPoint(obj, b, point)
            %IPNSROUNDDISTANCETOPOINT Euclidean distance from a point to an IPNS round (its real carrier).
            cs = obj.decodeIpnsRoundCenterAndSquaredRadius(b);
            center = cs.Center;
            sqR = cs.SquaredRadius;
            if sqR > 0.0
                radius = sqrt(sqR);
            else
                radius = 0.0;
            end
            normal = obj.decodeIpnsRoundVgaNormal(b);
            v = nuga.geometry.CGaGeometricSpaceCore.npSubtract(nuga.geometry.Vectors.vec(point), center);
            vPerp = double(normal.projectVector(v));
            vParSq = 0.0;
            for i = 1:numel(v)
                dd = v(i) - vPerp(i);
                vParSq = vParSq + dd * dd;
            end
            toBoundary = sqrt(vParSq) - radius;
            d = sqrt(vPerp(:).' * vPerp(:) + toBoundary * toBoundary);
        end

        % ------------------------------------------------------------------ supporting simplex
        function p = decodeOpnsFlatSimplexPoints(obj, b)
            %DECODEOPNSFLATSIMPLEXPOINTS Supporting simplex points of an OPNS flat.
            p = obj.decodeOpnsFlat(b).getSupportingSimplexPoints();
        end

        function p = decodeOpnsRoundSimplexPoints(obj, b)
            %DECODEOPNSROUNDSIMPLEXPOINTS Supporting simplex points of an OPNS round.
            p = obj.decodeOpnsRound(b).getSupportingSimplexPoints();
        end

        function p = decodeIpnsFlatSimplexPoints(obj, b)
            %DECODEIPNSFLATSIMPLEXPOINTS Supporting simplex points of an IPNS flat.
            p = obj.decodeIpnsFlat(b).getSupportingSimplexPoints();
        end

        function p = decodeIpnsRoundSimplexPoints(obj, b)
            %DECODEIPNSROUNDSIMPLEXPOINTS Supporting simplex points of an IPNS round.
            p = obj.decodeIpnsRound(b).getSupportingSimplexPoints();
        end

        % ------------------------------------------------------------------ blade conversion
        function r = opnsDirectionToFlat(obj, b, center)
            %OPNSDIRECTIONTOFLAT OPNS flat through center with the attitude of an OPNS direction.
            r = obj.opnsFlat(center, obj.decodeOpnsDirection(b).getVgaAttitude());
        end

        function r = opnsDirectionToTangent(obj, b, center)
            %OPNSDIRECTIONTOTANGENT OPNS tangent at center with the attitude of an OPNS direction.
            r = obj.opnsTangent(center, obj.decodeOpnsDirection(b).getVgaAttitude());
        end

        function r = opnsDirectionToRound(obj, b, center, squaredRadius)
            %OPNSDIRECTIONTOROUND OPNS round about center with the attitude of an OPNS direction.
            r = obj.opnsRound(center, obj.decodeOpnsDirection(b).getVgaAttitude(), squaredRadius);
        end

        function r = opnsFlatToDirection(obj, b)
            %OPNSFLATTODIRECTION OPNS direction of an OPNS flat.
            r = obj.opnsDirection(obj.decodeOpnsFlatVgaAttitude(b));
        end

        function r = opnsFlatToTangent(obj, b, probePoint)
            %OPNSFLATTOTANGENT OPNS tangent at the centre of an OPNS flat.
            if nargin < 3
                probePoint = [];
            end
            r = obj.decodeOpnsFlat(b, probePoint).getOpnsTangentBlade();
        end

        function r = opnsFlatToRound(obj, b, squaredRadius, probePoint)
            %OPNSFLATTOROUND OPNS round about the centre of an OPNS flat.
            if nargin < 4
                probePoint = [];
            end
            c = obj.decodeOpnsFlat(b, probePoint);
            r = obj.opnsRound(c.Center, c.getVgaAttitude(), squaredRadius);
        end

        function r = opnsTangentToDirection(obj, b)
            %OPNSTANGENTTODIRECTION OPNS direction of an OPNS tangent.
            r = obj.opnsDirection(obj.decodeOpnsTangentVgaAttitude(b));
        end

        function r = opnsTangentToFlat(obj, b)
            %OPNSTANGENTTOFLAT OPNS flat through the point of an OPNS tangent.
            r = obj.decodeOpnsTangent(b).getOpnsFlatBlade();
        end

        function r = opnsTangentToRound(obj, b, squaredRadius)
            %OPNSTANGENTTOROUND OPNS round about the point of an OPNS tangent.
            c = obj.decodeOpnsTangent(b);
            r = obj.opnsRound(c.Center, c.getVgaAttitude(), squaredRadius);
        end

        function r = opnsRoundToDirection(obj, b)
            %OPNSROUNDTODIRECTION OPNS direction of an OPNS round.
            r = obj.opnsDirection(obj.decodeOpnsRoundVgaAttitude(b));
        end

        function r = opnsRoundToFlat(obj, b)
            %OPNSROUNDTOFLAT OPNS flat through the centre of an OPNS round (the carrier flat).
            ct = obj.contractEi(b);
            r = obj.opnsFlat(obj.decodeRound(b), obj.getCgaEuclideanPart(ct));
        end

        function r = opnsRoundToTangent(obj, b)
            %OPNSROUNDTOTANGENT OPNS tangent at the centre of an OPNS round.
            ct = obj.contractEi(b);
            r = obj.opnsTangent(obj.decodeRound(b), obj.getCgaEuclideanPart(ct));
        end

        function r = ipnsDirectionToFlat(obj, b, center)
            %IPNSDIRECTIONTOFLAT IPNS flat through center with the attitude of an IPNS direction.
            r = obj.ipnsFlat(center, obj.decodeIpnsDirection(b).getVgaAttitude());
        end

        function r = ipnsDirectionToTangent(obj, b, center)
            %IPNSDIRECTIONTOTANGENT IPNS tangent at center with the attitude of an IPNS direction.
            r = obj.ipnsTangent(center, obj.decodeIpnsDirection(b).getVgaAttitude());
        end

        function r = ipnsDirectionToRound(obj, b, center, squaredRadius)
            %IPNSDIRECTIONTOROUND IPNS round about center with the attitude of an IPNS direction.
            r = obj.ipnsRound(center, obj.decodeIpnsDirection(b).getVgaAttitude(), squaredRadius);
        end

        function r = ipnsFlatToDirection(obj, b)
            %IPNSFLATTODIRECTION IPNS direction of an IPNS flat.
            r = obj.ipnsDirection(obj.decodeIpnsFlatVgaAttitude(b));
        end

        function r = ipnsFlatToTangent(obj, b, probePoint)
            %IPNSFLATTOTANGENT IPNS tangent at the centre of an IPNS flat.
            if nargin < 3
                probePoint = [];
            end
            r = obj.decodeIpnsFlat(b, probePoint).getIpnsTangentBlade();
        end

        function r = ipnsFlatToRound(obj, b, squaredRadius, probePoint)
            %IPNSFLATTOROUND IPNS round about the centre of an IPNS flat.
            if nargin < 4
                probePoint = [];
            end
            c = obj.decodeIpnsFlat(b, probePoint);
            r = obj.ipnsRound(c.Center, c.getVgaAttitude(), squaredRadius);
        end

        function r = ipnsTangentToDirection(obj, b)
            %IPNSTANGENTTODIRECTION IPNS direction of an IPNS tangent.
            r = obj.ipnsDirection(obj.decodeIpnsTangentVgaAttitude(b));
        end

        function r = ipnsTangentToFlat(obj, b)
            %IPNSTANGENTTOFLAT IPNS flat through the point of an IPNS tangent.
            r = obj.decodeIpnsTangent(b).getIpnsFlatBlade();
        end

        function r = ipnsTangentToRound(obj, b, squaredRadius)
            %IPNSTANGENTTOROUND IPNS round about the point of an IPNS tangent.
            c = obj.decodeIpnsTangent(b);
            r = obj.ipnsRound(c.Center, c.getVgaAttitude(), squaredRadius);
        end

        function r = ipnsRoundToDirection(obj, b)
            %IPNSROUNDTODIRECTION IPNS direction of an IPNS round.
            r = obj.ipnsDirection(obj.decodeIpnsRoundVgaAttitude(b));
        end

        function r = ipnsRoundToFlat(obj, b)
            %IPNSROUNDTOFLAT IPNS flat through the centre of an IPNS round (the carrier flat).
            ct = obj.contractEi(b);
            r = obj.ipnsFlat(obj.decodeRound(b), obj.ipnsRoundAttitudeFromContraction(ct));
        end

        function r = ipnsRoundToTangent(obj, b)
            %IPNSROUNDTOTANGENT IPNS tangent at the centre of an IPNS round.
            ct = obj.contractEi(b);
            r = obj.ipnsTangent(obj.decodeRound(b), obj.ipnsRoundAttitudeFromContraction(ct));
        end

        % ------------------------------------------------------------------ normalization
        function r = normalizeOpnsDirection(obj, b)
            %NORMALIZEOPNSDIRECTION OPNS direction divided by its weight.
            r = obj.normalized(b, obj.decodeOpnsDirectionWeight(b));
        end

        function r = normalizeOpnsFlat(obj, b)
            %NORMALIZEOPNSFLAT OPNS flat divided by its weight.
            r = obj.normalized(b, obj.decodeOpnsFlatWeight(b));
        end

        function r = normalizeOpnsTangent(obj, b)
            %NORMALIZEOPNSTANGENT OPNS tangent divided by its weight.
            r = obj.normalized(b, obj.decodeOpnsTangentWeight(b));
        end

        function r = normalizeOpnsRound(obj, b)
            %NORMALIZEOPNSROUND OPNS round divided by its weight.
            r = obj.normalized(b, obj.decodeOpnsRoundWeight(b));
        end

        function r = normalizeOpnsBlade(obj, b)
            %NORMALIZEOPNSBLADE OPNS blade divided by its weight.
            r = obj.normalized(b, obj.decodeOpnsBladeWeight(b));
        end

        function r = normalizeIpnsDirection(obj, b)
            %NORMALIZEIPNSDIRECTION IPNS direction divided by its weight.
            r = obj.normalized(b, obj.decodeIpnsDirectionWeight(b));
        end

        function r = normalizeIpnsFlat(obj, b)
            %NORMALIZEIPNSFLAT IPNS flat divided by its weight.
            r = obj.normalized(b, obj.decodeIpnsFlatWeight(b));
        end

        function r = normalizeIpnsTangent(obj, b)
            %NORMALIZEIPNSTANGENT IPNS tangent divided by its weight.
            r = obj.normalized(b, obj.decodeIpnsTangentWeight(b));
        end

        function r = normalizeIpnsRound(obj, b)
            %NORMALIZEIPNSROUND IPNS round divided by its weight.
            r = obj.normalized(b, obj.decodeIpnsRoundWeight(b));
        end

        function r = normalizeIpnsBlade(obj, b)
            %NORMALIZEIPNSBLADE IPNS blade divided by its weight.
            r = obj.normalized(b, obj.decodeIpnsBladeWeight(b));
        end

        function r = normalizeDirection(obj, b)
            %NORMALIZEDIRECTION Direction divided by its weight.
            r = obj.normalized(b, obj.decodeDirectionWeight(b));
        end

        function r = normalizeFlat(obj, b)
            %NORMALIZEFLAT Flat divided by its weight.
            r = obj.normalized(b, obj.decodeFlatWeight(b));
        end

        function r = normalizeTangent(obj, b)
            %NORMALIZETANGENT Tangent divided by its weight.
            r = obj.normalized(b, obj.decodeTangentWeight(b));
        end

        function r = normalizeRound(obj, b)
            %NORMALIZEROUND Round divided by its weight.
            r = obj.normalized(b, obj.decodeRoundWeight(b));
        end

        function r = normalizeBlade(obj, b)
            %NORMALIZEBLADE Blade divided by its weight.
            r = obj.normalized(b, obj.decodeBladeWeight(b));
        end

        % ------------------------------------------------------------------ hypersphere decoders
        function c = decodeIpnsHyperSphere(obj, b)
            %DECODEIPNSHYPERSPHERE Components of an IPNS hypersphere (a tangent when rho^2 = 0).
            [ok, w, center, sqR] = obj.tryDecodeIpnsHyperSphereCore(double(b.toVector()));
            if ~ok
                error('nuga:RuntimeError', 'Degenerate hypersphere: its e_o coefficient is zero.');
            end
            att = obj.EuclideanSpaceBase.pseudoscalar(-w);
            if sqR == 0.0
                c = obj.makeComponents('tangentFromAttitude', att, center);
                return;
            end
            c = obj.makeComponents('roundFromAttitude', att, center, sqR);
        end

        function c = decodeIpnsHyperSphereCenter(obj, b)
            %DECODEIPNSHYPERSPHERECENTER Centre of an IPNS hypersphere.
            [ok, ~, c] = obj.tryDecodeIpnsHyperSphereCore(double(b.toVector()));
            if ~ok
                error('nuga:RuntimeError', 'Degenerate hypersphere: cannot extract center from zero weight.');
            end
        end

        function r = decodeIpnsHyperSphereWeightAndCenter(obj, b)
            %DECODEIPNSHYPERSPHEREWEIGHTANDCENTER Struct (Weight, Center) of an IPNS hypersphere.
            [ok, w, center] = obj.tryDecodeIpnsHyperSphereCore(double(b.toVector()));
            if ~ok
                error('nuga:RuntimeError', 'Degenerate hypersphere: weight is zero.');
            end
            r = nuga.geometry.CGaGeometricSpaceCore.weightAndCenter(abs(w), center);
        end

        function r = decodeIpnsHyperSphereCenterAndSquaredRadius(obj, b)
            %DECODEIPNSHYPERSPHERECENTERANDSQUAREDRADIUS Struct (Center, SquaredRadius) of an IPNS hypersphere.
            [ok, ~, center, sqR] = obj.tryDecodeIpnsHyperSphereCore(double(b.toVector()));
            if ~ok
                error('nuga:RuntimeError', 'Degenerate hypersphere: weight is zero.');
            end
            r = nuga.geometry.CGaGeometricSpaceCore.centerAndSquaredRadius(center, sqR);
        end

        function r = decodeIpnsHyperSphereSquaredRadius(obj, b)
            %DECODEIPNSHYPERSPHERESQUAREDRADIUS Squared radius of an IPNS hypersphere (0 when degenerate).
            [ok, ~, ~, sqR] = obj.tryDecodeIpnsHyperSphereCore(double(b.toVector()));
            if ok
                r = sqR;
            else
                r = 0.0;
            end
        end
    end

    % =====================================================================
    % Internal helpers and layout hooks (Python private members).
    methods (Hidden)
        % ------------------------------------------------------------------ layout hooks
        function w = eoCoefficient(obj, v)
            %EOCOEFFICIENT The e_o coefficient of a CGA vector: v_- - v_+.
            w = v(obj.EMinusIndex) - v(obj.EPlusIndex);
        end

        function e = euclideanCoordinates(obj, v)
            %EUCLIDEANCOORDINATES The first n coordinates of a CGA vector.
            v = double(v);
            e = v(1:obj.EuclideanSpaceBase.Dimensions);
            e = e(:);
        end

        function name = componentsType(obj) %#ok<MANU>
            %COMPONENTSTYPE Class name of the blade components (Python class attribute _components).
            name = 'nuga.geometry.CanonicalCGaBladeComponents';
        end

        function c = makeComponents(obj, factory, varargin)
            %MAKECOMPONENTS self._components.<factory>(self, ...) through componentsType.
            c = feval([obj.componentsType() '.' factory], obj, varargin{:});
        end

        function s = identity(obj)
            %IDENTITY The identity similitude (no reflections).
            s = obj.Space.similitude(zeros(obj.Dim, 0));
        end

        % ------------------------------------------------------------------ column helpers
        function [col, c] = centerColumn(obj, center, extra)
            %CENTERCOLUMN Column c + (|c|^2 - 1 + extra)/2 e_+ + (|c|^2 + 1 + extra)/2 e_- and the centre.
            if nargin < 3
                extra = 0.0;
            end
            dim = obj.Dim;
            nEuc = dim - 2;
            c = nuga.geometry.Vectors.vec(center);
            nuga.geometry.CGaGeometricSpaceCore.needLength(c, nEuc);
            col = zeros(dim, 1);
            sq = 0.0;
            for i = 1:nEuc
                col(i) = c(i);
                sq = sq + c(i) * c(i);
            end
            col(dim - 1) = 0.5 * (sq - 1.0) + 0.5 * extra;   % adding 0.0 leaves the value bit-identical
            col(dim) = 0.5 * (sq + 1.0) + 0.5 * extra;
        end

        function m = translatedColumns(obj, c, a)
            %TRANSLATEDCOLUMNS Columns a_i + (c . a_i) e_inf (T_c[a_i] and IPNS hyperplanes through c).
            dim = obj.Dim;
            nEuc = dim - 2;
            k = size(a, 2);
            m = zeros(dim, k);
            if k > 0
                nuga.geometry.CGaGeometricSpaceCore.needLength(c, nEuc);
                if size(a, 1) < nEuc
                    error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', size(a, 1) + 1, size(a, 1));
                end
            end
            for col = 1:k
                dist = 0.0;
                for row = 1:nEuc
                    ai = a(row, col);
                    m(row, col) = ai;
                    dist = dist + c(row) * ai;
                end
                m(dim - 1, col) = dist;
                m(dim, col) = dist;
            end
        end

        % ------------------------------------------------------------------ span writers (column helpers)
        function col = writeIpnsSphere(obj, col, center, radiusSquared, dim) %#ok<INUSL>
            %WRITEIPNSSPHERE c + ((|c|^2 - rho^2)/2 -+ 1/2) in e_+/e_-; an empty centre is the origin. Returns col.
            nuga.geometry.CGaGeometricSpaceCore.needRoom(col, numel(center));
            cSq = 0.0;
            for i = 1:numel(center)
                col(i) = center(i);
                cSq = cSq + center(i) * center(i);
            end
            eInf = 0.5 * (cSq - radiusSquared);
            col(dim - 1) = eInf - 0.5;
            col(dim) = eInf + 0.5;
        end

        function col = writeIpnsPlane(obj, col, normal, distance, dim) %#ok<INUSL>
            %WRITEIPNSPLANE n + delta e_inf into col. Returns col.
            nuga.geometry.CGaGeometricSpaceCore.needRoom(col, numel(normal));
            for i = 1:numel(normal)
                col(i) = normal(i);
            end
            col(dim - 1) = distance;
            col(dim) = distance;
        end

        function m = writeRotationPair(obj, m, j, dim, u, v, cosHalf, sinHalf, pivot) %#ok<INUSL>
            %WRITEROTATIONPAIR Columns j = cos(t/2) u + sin(t/2) v and j+1 = u (applied first), as planes through pivot.
            %   j is a 1-based column; pivot (default [] = the origin). Returns m.
            if nargin < 9
                pivot = [];
            end
            n = numel(u);
            hasPivot = numel(pivot) > 0;
            mDot = 0.0;
            uDot = 0.0;
            for i = 1:n
                ui = u(i);
                mi = cosHalf * ui + sinHalf * v(i);
                m(i, j) = mi;
                m(i, j + 1) = ui;
                if hasPivot
                    mDot = mDot + mi * pivot(i);
                    uDot = uDot + ui * pivot(i);
                end
            end
            m(dim - 1, j) = mDot;
            m(dim, j) = mDot;
            m(dim - 1, j + 1) = uDot;
            m(dim, j + 1) = uDot;
        end

        function m = writeRotationPair3d(obj, m, j, dim, u, v, cosHalf, sinHalf, uDotPivot, vDotPivot) %#ok<INUSL>
            %WRITEROTATIONPAIR3D 3D rotation pair with precomputed pivot products (j 1-based). Returns m.
            for i = 1:3
                m(i, j) = cosHalf * u(i) + sinHalf * v(i);
                m(i, j + 1) = u(i);
            end
            mDot = cosHalf * uDotPivot + sinHalf * vDotPivot;
            m(dim - 1, j) = mDot;
            m(dim, j) = mDot;
            m(dim - 1, j + 1) = uDotPivot;
            m(dim, j + 1) = uDotPivot;
        end

        function m = writeTranslationPair(obj, m, j, dim, unitDirection, distance) %#ok<INUSL>
            %WRITETRANSLATIONPAIR Two parallel planes distance/2 apart (j 1-based). Returns m.
            for i = 1:numel(unitDirection)
                m(i, j) = unitDirection(i);
                m(i, j + 1) = unitDirection(i);
            end
            m(dim - 1, j) = 0.0;
            m(dim, j) = 0.0;
            m(dim - 1, j + 1) = -0.5 * distance;
            m(dim, j + 1) = -0.5 * distance;
        end

        function m = writeDilationPair(obj, m, j, dim, center, scale)
            %WRITEDILATIONPAIR Two concentric IPNS spheres (rho^2 = scale * r, then r = 1 + |c|^2) through writeIpnsSphere. Returns m.
            r = 1.0 + sum(center(:) .^ 2);
            col0 = obj.writeIpnsSphere(zeros(dim, 1), center, scale * r, dim);
            col1 = obj.writeIpnsSphere(zeros(dim, 1), center, r, dim);
            m(:, j) = col0;
            m(:, j + 1) = col1;
        end

        function m = writeOriginReflectionPair(obj, m, j, dim) %#ok<INUSL>
            %WRITEORIGINREFLECTIONPAIR Reflections in e_+ and e_-: together the versor o ^ inf (x -> -x). Returns m.
            m(dim - 1, j) = 1.0;
            m(dim, j + 1) = 1.0;
        end

        function s = minkowskiInner(obj, x, y, dim) %#ok<INUSL>
            %MINKOWSKIINNER x . y in the canonical Minkowski metric (+, ..., +, -).
            s = 0.0;
            for i = 1:dim - 1
                s = s + x(i) * y(i);
            end
            s = s - x(dim) * y(dim);
        end

        function [d, u, v] = getAxisFrame3d(obj, axisDirection)
            %GETAXISFRAME3D Unit axis d and an orthonormal pair (u, v) completing a right-handed frame.
            a = nuga.geometry.Vectors.vec(axisDirection, 3);
            axisNorm = sqrt(a.' * a);
            if ~(axisNorm > obj.Tolerances.Zero)
                error('nuga:ValueError', 'Axis direction cannot be zero.');
            end
            d = a / axisNorm;
            if abs(d(1)) < abs(d(2))
                if abs(d(1)) < abs(d(3))
                    u = [0.0; -d(3); d(2)];
                else
                    u = [-d(2); d(1); 0.0];
                end
            else
                if abs(d(2)) < abs(d(3))
                    u = [d(3); 0.0; -d(1)];
                else
                    u = [-d(2); d(1); 0.0];
                end
            end
            u = u / sqrt(u.' * u);
            v = [d(2) * u(3) - d(3) * u(2); d(3) * u(1) - d(1) * u(3); d(1) * u(2) - d(2) * u(1)];
        end

        function s = sim(obj, normals)
            %SIM CanonicalSimilitude of the normals with scale 1.
            s = nuga.CanonicalSimilitude(obj.Space, normals, 1.0);
        end

        function checkDim(obj, nRequired, message)
            %CHECKDIM RuntimeError(message) unless the Euclidean dimension is nRequired.
            if obj.Dim - 2 ~= nRequired
                error('nuga:RuntimeError', '%s', message);
            end
        end

        function s = loxodromicDilationTranslation(obj, translationDir, translationDist, scalingFactor)
            %LOXODROMICDILATIONTRANSLATION x -> s x + d w (second overload of loxodromicTransformation).
            if isempty(translationDir)
                error('nuga:ValueError', 'translation_dir');
            end
            dim = obj.Dim;
            n = dim - 2;
            w = nuga.geometry.Vectors.vec(translationDir);
            if numel(w) ~= n
                error('nuga:ValueError', 'Direction dimension must be %d.', n);
            end
            if ~(scalingFactor > 0.0) || ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be positive and finite.');
            end
            if ~isfinite(translationDist)
                error('nuga:ValueError', 'Translation distance must be finite.');
            end
            needsTranslation = abs(translationDist) > obj.Tolerances.Geometric;
            needsScale = abs(scalingFactor - 1.0) > obj.Tolerances.Geometric;
            direction = zeros(n, 1);
            if needsTranslation
                dirNorm = norm(w);
                if ~(dirNorm > obj.Tolerances.Zero)
                    error('nuga:ValueError', 'Translation direction cannot be zero.');
                end
                direction = w / dirNorm;
            end
            colCount = 2 * needsTranslation + 2 * needsScale;
            if colCount == 0
                s = obj.identity();
                return;
            end
            m = zeros(dim, colCount);
            j = 1;
            if needsTranslation
                m = obj.writeTranslationPair(m, j, dim, direction, translationDist);
                j = j + 2;
            end
            if needsScale
                m = obj.writeDilationPair(m, j, dim, [], scalingFactor);
            end
            s = obj.sim(m);
        end

        function s = circularRotationCore(obj, sphere, plane, angle)
            %CIRCULARROTATIONCORE Rotation about the circle sphere ^ plane (normalized, plane made orthogonal).
            ang = nuga.geometry.Vectors.angle(angle);
            dim = obj.Dim;
            sphereSq = obj.minkowskiInner(sphere, sphere, dim);
            if ~(sphereSq > obj.Tolerances.Zero)
                error('nuga:ValueError', 'Circular rotation requires a real sphere (positive squared radius).');
            end
            sphere = sphere * (1.0 / sqrt(sphereSq));
            overlap = obj.minkowskiInner(plane, sphere, dim);
            plane = plane - overlap * sphere;
            planeSq = obj.minkowskiInner(plane, plane, dim);
            if ~(planeSq > obj.Tolerances.Geometric)
                error('nuga:ValueError', 'The plane does not intersect the sphere in a real circle.');
            end
            plane = plane * (1.0 / sqrt(planeSq));
            if abs(ang.RadiansValue) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            [c, sn] = ang.halfPolarAngle();
            m = zeros(dim, 2);
            m(:, 1) = c * sphere + sn * plane;
            m(:, 2) = sphere;
            s = obj.sim(m);
        end

        % ------------------------------------------------------------------ is-same
        function tf = isSame(obj, decoder, b1, b2, normalizeAttitudes, tolerance) %#ok<INUSL>
            %ISSAME decoder(b1).isSameAs(decoder(b2), normalizeAttitudes, tolerance).
            tf = decoder(b1).isSameAs(decoder(b2), normalizeAttitudes, tolerance);
        end

        % ------------------------------------------------------------------ helpers shared by the decoders
        function r = contractEi(obj, b)
            %CONTRACTEI (-e_inf) _| X.
            r = b.vectorLeftContraction(obj.CgaEiNegVector);
        end

        function r = contractEo(obj, b)
            %CONTRACTEO (-e_o) _| X.
            r = b.vectorLeftContraction(obj.CgaEoNegVector);
        end

        function q = pointVector(obj, point)
            %POINTVECTOR ToCGaPointVector: the unit-weight conformal point p + e_o + |p|^2/2 e_inf (coordinates).
            p = nuga.geometry.Vectors.vec(point);
            n = obj.EuclideanSpaceBase.Dimensions;
            if numel(p) ~= n
                error('nuga:ValueError', 'Point dimension must be %d.', n);
            end
            q = zeros(obj.Dim, 1);
            q(1:n) = p;
            sq = p.' * p;
            q(end - 1) = -0.5 + 0.5 * sq;
            q(end) = 0.5 + 0.5 * sq;
        end

        function w = ipw(obj)
            %IPW Inverse pseudoscalar weight of the Minkowski space.
            w = obj.Space.inversePseudoscalarWeight();
        end

        function m = decodeMotion(obj, versor)
            %DECODEMOTION The nuga.geometry.EuclideanMotion x -> s R x + t of a versor that keeps e_inf up to a factor.
            %   det(R) is -1 for an odd versor.
            n = obj.Dim - 2;
            S = versor.getSimilarityMatrix();
            [v, w] = obj.toNullCoordinates(S * obj.nullBasis());
            if norm(v(:, n + 2)) > obj.Tolerances.Geometric * norm(S, 'fro')
                error('nuga:ValueError', 'The versor does not map planes to planes, so it is not a Euclidean similarity.');
            end
            m = nuga.geometry.EuclideanMotion(v(:, 1:n) * sign(w(n + 1)), v(:, n + 1) / w(n + 1), 1 / abs(w(n + 1)));
        end

        function F = withVelocityField(obj, versor, f)
            %WITHVELOCITYFIELD The SimilitudeTangent of a versor whose map moves the points with a nuga.geometry.VelocityField.
            [n, p] = size(f.Linear);
            B = obj.nullBasis();
            E = B(:, 1:n); o = B(:, n + 1); i = B(:, n + 2);
            W = zeros(n + 2, n + 2, p);
            for k = 1:p
                h = E * f.Angular(:, :, k) * E.' / 2 - (E * f.Linear(:, k)) * i.' - (E * f.Special(:, k)) * o.' + f.Scale(k) * (o * i.');
                W(:, :, k) = h - h.';
            end
            F = nuga.calculus.SimilitudeTangent(versor, zeros(1, p), W);
        end

        function f = velocityField(obj, versor)
            %VELOCITYFIELD The nuga.geometry.VelocityField of a versor with rates.
            n = obj.Dim - 2;
            p = versor.DirectionCount;
            inside = obj.Space.getMetricMatrix() * obj.nullBasis();
            a = zeros(n, p); W = zeros(n, n, p); r = zeros(1, p); b = zeros(n, p);
            for k = 1:p
                [v, w] = obj.toNullCoordinates(versor.BivectorRates(:, :, k) * inside);
                W(:, :, k) = (v(:, 1:n) - v(:, 1:n).') / 2;
                a(:, k) = v(:, n + 1);
                b(:, k) = v(:, n + 2);
                r(k) = -w(n + 1);
            end
            f = nuga.geometry.VelocityField(n, p, 'Linear', a, 'Angular', W, 'Scale', r, 'Special', b);
        end

        function M = nullMatrix(obj, versor)
            %NULLMATRIX The matrix of a versor on the null coordinates (v, w, s) of v + w e_o + s e_inf.
            [v, w, s] = obj.toNullCoordinates(versor.getIsometryMatrix() * obj.nullBasis());
            M = [v; w; s];
        end

        function f = fromNullMatrix(obj, M)
            %FROMNULLMATRIX The versor with a matrix on the null coordinates, the inverse of nullMatrix.
            n = obj.Dim - 2;
            [v, w, s] = obj.toNullCoordinates(eye(n + 2));
            X = M * [v; w; s];
            f = obj.Space.similitudeFromIsometryMatrix(obj.fromNullCoordinates(X(1:n, :), X(n + 1, :), X(n + 2, :)), 1);
        end

        function B = nullBasis(obj)
            %NULLBASIS The coordinates of the Euclidean unit vectors, e_o and e_inf as columns.
            n = obj.Dim - 2;
            B = obj.fromNullCoordinates([eye(n), zeros(n, 2)], [zeros(1, n), 1, 0], [zeros(1, n), 0, 1]);
        end

        function n = nullSquaredNorms(obj) %#ok<MANU>
            %NULLSQUAREDNORMS Euclidean squared norms of the coordinates of [e_o, e_inf] (layout hook).
            n = [0.5, 2.0];
        end

        function m = fromNullCoordinates(obj, euclidean, weights, infinities) %#ok<INUSL>
            %FROMNULLCOORDINATES Columns v + w*e_o + s*e_inf = v + (s - w/2)*e_+ + (s + w/2)*e_- (layout hook).
            m = [euclidean; infinities - 0.5 * weights; infinities + 0.5 * weights];
        end

        function [euclidean, weights, infinities] = toNullCoordinates(obj, basis)
            %TONULLCOORDINATES Euclidean parts and coefficients of e_o and e_inf of the columns (layout hook).
            n = obj.Dim - 2;
            ep = basis(n + 1, :);
            em = basis(n + 2, :);
            euclidean = basis(1:n, :);
            weights = em - ep;
            infinities = 0.5 * (em + ep);
        end

        function tf = isNullBlade(obj, b)
            %ISNULLBLADE X^2 = 0 test that separates tangents from rounds, for a blade with inf _| X ~= 0.
            %   True when |rho^2| is zero within rounding for the size N = 1 + |c|^2 of the blade.
            %   The rank of the metric Gram matrix is not enough: its smallest eigenvalue is
            %   about rho^2/N^2, below the rank tolerance for a round far from the origin.
            [center, squaredRadius] = obj.decodeRound(b);
            sz = 1.0 + center.' * center;
            tf = ~(abs(squaredRadius) > sz * min(obj.Tolerances.Zero * sz, obj.Tolerances.Geometric));
        end

        function s = euclideanNormOfVector(obj, b)
            %EUCLIDEANNORMOFVECTOR Norm of the Euclidean coordinates of a CGA vector.
            v = double(b.toVector());
            sq = 0.0;
            for i = 1:obj.EuclideanSpaceBase.Dimensions
                sq = sq + v(i) * v(i);
            end
            s = sqrt(sq);
        end

        function r = normalized(obj, b, weight)
            %NORMALIZED b / weight (b itself for a weight below the zero tolerance).
            if abs(weight) <= obj.Tolerances.Zero
                r = b;
            else
                r = b.divide(weight);
            end
        end

        % ------------------------------------------------------------------ internal helpers
        function tf = isEiWedgeZero(obj, b)
            %ISEIWEDGEZERO inf ^ X = 0: the residual |e^_inf - Q Q' e^_inf| of the orthonormal basis Q.
            dim = obj.Dim;
            k = b.SubspaceDimensions;
            if k >= dim || b.Weight == 0.0
                tf = true;
                return;
            end
            if k == 0
                tf = false;
                return;
            end
            q = b.BasisMatrix;
            ep = obj.EPlusIndex;
            em = obj.EMinusIndex;
            r = zeros(dim, 1);
            r(ep) = 1.0;
            r(em) = 1.0;
            for j = 1:k
                c = q(ep, j) + q(em, j);
                if c == 0.0
                    continue;
                end
                r = r - c * q(:, j);
            end
            resSq = 0.0;
            for i = 1:dim
                resSq = resSq + r(i) * r(i);
            end
            tf = sqrt(resSq) <= obj.Tolerances.Geometric * sqrt(2.0);
        end

        function tf = isEiContractionZero(obj, b)
            %ISEICONTRACTIONZERO inf _| X = 0: |Q' M e_inf| with <q_j, e_inf> = q_j+ - q_j-.
            k = b.SubspaceDimensions;
            if k == 0 || b.Weight == 0.0
                tf = true;
                return;
            end
            q = b.BasisMatrix;
            ep = obj.EPlusIndex;
            em = obj.EMinusIndex;
            s = 0.0;
            for j = 1:k
                c = q(ep, j) - q(em, j);
                s = s + c * c;
            end
            tf = sqrt(s) <= obj.Tolerances.Geometric * sqrt(2.0);
        end

        function normal = ipnsHyperPlaneVgaNormalCore(obj, s)
            %IPNSHYPERPLANEVGANORMALCORE Euclidean normal (signed) of the IPNS hyperplane coordinates s.
            n = obj.EuclideanSpaceBase.Dimensions;
            d = double(s(1:n));
            if mod(n - 1, 2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            normal = obj.EuclideanSpaceBase.vector(d(:), 'Weight', sgn);
            if normal.SubspaceDimensions ~= 1
                error('nuga:RuntimeError', 'Degenerate hyperplane: zero Euclidean normal component.');
            end
        end

        function c = ipnsHyperPlaneCenterCore(obj, s, probePoint)
            %IPNSHYPERPLANECENTERCORE Foot point q - ((n.q - delta)/|n|^2) n of pi = n + delta e_inf (q = origin when no probe).
            n = obj.EuclideanSpaceBase.Dimensions;
            nSq = 0.0;
            for i = 1:n
                nSq = nSq + s(i) * s(i);
            end
            delta = 0.5 * (s(obj.EPlusIndex) + s(obj.EMinusIndex));
            if ~(sqrt(nSq) > obj.Tolerances.Zero * max(1.0, abs(delta)))
                error('nuga:RuntimeError', 'Degenerate hyperplane: zero Euclidean normal component.');
            end
            if isempty(probePoint)
                f = delta / nSq;
                c = zeros(n, 1);
                for i = 1:n
                    c(i) = f * s(i);
                end
                return;
            end
            q = nuga.geometry.Vectors.vec(probePoint);
            if numel(q) ~= n
                error('nuga:ValueError', 'Probe point dimension must be %d.', n);
            end
            nDotQ = 0.0;
            for i = 1:n
                nDotQ = nDotQ + s(i) * q(i);
            end
            g = (nDotQ - delta) / nSq;
            c = zeros(n, 1);
            for i = 1:n
                c(i) = q(i) - g * s(i);
            end
        end

        function r = ipnsRoundAttitudeFromContraction(obj, c)
            %IPNSROUNDATTITUDEFROMCONTRACTION Euclidean attitude of an IPNS round from c = (-e_inf) _| X.
            sgn = double(bitand(obj.EuclideanSpaceBase.Dimensions, 2) - 1);
            r = obj.getCgaEuclideanPart(c.times(sgn * obj.ipw())).gaUndual();
        end

        function tf = isPointMetricOrthogonalTo(obj, b, point)
            %ISPOINTMETRICORTHOGONALTO The conformal point x satisfies x _| X = 0 (within the geometric tolerance).
            if isempty(point)
                error('nuga:ValueError', 'point');
            end
            if b.SubspaceDimensions == 0
                % x _| s = 0 for every vector x and scalar s: the IPNS of a scalar is the whole space
                % (C# returns Weight == 0; see PORTING_NOTES.md, Geometry findings).
                nuga.geometry.Vectors.vec(point);
                tf = true;
                return;
            end
            p = double(obj.point(point).toVector());
            cross = double(b.getMetricCrossVector(p));
            tf = norm(cross) <= obj.Tolerances.Geometric * norm(p);
        end

        function [ok, w, center, sqR] = tryDecodeIpnsHyperSphereCore(obj, s)
            %TRYDECODEIPNSHYPERSPHERECORE sigma = w(c + e_o + beta e_inf): w = s_- - s_+, c = s_E / w, rho^2 = |c|^2 - (s_+ + s_-)/w.
            %   ok is false when w is not significant.
            n = obj.EuclideanSpaceBase.Dimensions;
            sPlus = s(obj.EPlusIndex);
            sMinus = s(obj.EMinusIndex);
            w = sMinus - sPlus;
            center = zeros(n, 1);
            if ~obj.isOriginWeightSignificant(w, s)
                ok = false;
                sqR = 0.0;
                return;
            end
            scale = 1.0 / w;
            cSq = 0.0;
            for i = 1:n
                ci = s(i) * scale;
                center(i) = ci;
                cSq = cSq + ci * ci;
            end
            rSq = cSq - (sPlus + sMinus) * scale;
            if abs(rSq) <= obj.Tolerances.Zero * max(1.0, cSq)
                sqR = 0.0;
            else
                sqR = rSq;
            end
            ok = true;
        end

        function [center, squaredRadius] = decodeRound(obj, b, isIpns, isTangent)
            %DECODEROUND Centre and squared radius of a round or tangent, independent of its weight.
            %   isIpns (default false) changes only the sign of the squared radius; isTangent
            %   (default false) returns squared radius 0. See nuga.geometry.ConformalRounds.decode.
            if nargin < 3
                isIpns = false;
            end
            if nargin < 4
                isTangent = false;
            end
            [euclidean, weights, infinities] = obj.toNullCoordinates(b.BasisMatrix);
            [center, squaredRadius] = nuga.geometry.ConformalRounds.decode(euclidean, weights, infinities, isTangent);
            if isIpns
                squaredRadius = -squaredRadius;
            end
        end

        function p = extractEuclideanPoint(obj, v, w)
            %EXTRACTEUCLIDEANPOINT Euclidean coordinates of v times 1/w (RuntimeError when w is not significant).
            if ~obj.isOriginWeightSignificant(w, v)
                error('nuga:RuntimeError', 'CGA element is a pure direction with no center.');
            end
            n = obj.EuclideanSpaceBase.Dimensions;
            scale = 1.0 / w;
            e = obj.euclideanCoordinates(v);
            p = zeros(n, 1);
            for i = 1:n
                p(i) = e(i) * scale;
            end
        end

        function u = getPlaneUnitNormal(obj, plane)
            %GETPLANEUNITNORMAL Unit normal of a grade-1 blade (the normal) or of a grade n-1 blade (the plane).
            if isempty(plane)
                error('nuga:ValueError', 'plane');
            end
            n = obj.EuclideanSpaceBase.Dimensions;
            if plane.SpaceDimensions ~= n
                error('nuga:ValueError', 'Plane ambient dimension must be %d.', n);
            end
            if plane.Weight == 0.0
                error('nuga:ValueError', 'Plane blade has zero weight.');
            end
            if plane.SubspaceDimensions == 1            % first, so that n = 2 is not ambiguous
                normal = double(plane.toVector());
            elseif plane.SubspaceDimensions == n - 1
                normal = double(plane.gaDual().toVector());
            else
                error('nuga:ValueError', ['Expected a hyperplane (grade n' char(8722) '1) or its normal (grade 1).']);
            end
            nrm = norm(normal);
            if ~(nrm > obj.Tolerances.Zero)
                error('nuga:ValueError', 'Plane normal is degenerate.');
            end
            u = normal / nrm;
        end
    end

    methods (Static, Hidden)
        function s = centerAndSquaredRadius(center, squaredRadius)
            %CENTERANDSQUAREDRADIUS Python NamedTuple CenterAndSquaredRadius as a struct (Center, SquaredRadius).
            s = struct('Center', {center}, 'SquaredRadius', {squaredRadius});
        end

        function s = weightAndCenter(weight, center)
            %WEIGHTANDCENTER Python NamedTuple WeightAndCenter as a struct (Weight, Center).
            s = struct('Weight', {weight}, 'Center', {center});
        end

        function tf = isEven(k)
            %ISEVEN Python module function _is_even.
            tf = mod(k, 2) == 0;
        end

        function tf = isOriginWeightSignificant(w, v)
            %ISORIGINWEIGHTSIGNIFICANT w finite and |w| > 64 eps max|v| (NaN entries of v propagate, as in NumPy).
            if isempty(v)
                m = 0.0;
            else
                m = max(abs(double(v(:))), [], 'includenan');
            end
            tf = isfinite(w) && abs(w) > nuga.geometry.CGaGeometricSpaceCore.OriginWeightRelativeTolerance * m;
        end

        function pts = pointList(points)
            %POINTLIST Python [vec(p) for p in points] as a cell array of column vectors.
            pts = cell(1, numel(points));
            for i = 1:numel(points)
                pts{i} = nuga.geometry.Vectors.vec(points{i});
            end
        end

        function x = toFloat(value)
            %TOFLOAT Python float(value): TypeError unless value is a real scalar.
            if (~isnumeric(value) && ~islogical(value)) || ~isscalar(value) || ~isreal(value)
                if isempty(value)
                    error('nuga:TypeError', 'float() argument must be a string or a real number, not ''NoneType''');
                end
                error('nuga:TypeError', 'only 0-dimensional arrays can be converted to Python scalars');
            end
            x = double(value);
        end

        function needLength(x, n)
            %NEEDLENGTH IndexError (as NumPy) when x has fewer than n entries.
            if numel(x) < n
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', numel(x) + 1, numel(x));
            end
        end

        function needRoom(col, n)
            %NEEDROOM IndexError (as NumPy) when n entries do not fit in col.
            if n > numel(col)
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', numel(col) + 1, numel(col));
            end
        end

        function r = headRows(b, n)
            %HEADROWS NumPy b[:n, :] (at most n rows).
            r = b(1:min(n, size(b, 1)), :);
        end

        function m = npAssign(m, rows, cols, src)
            %NPASSIGN NumPy m[rows, cols] = src: a source dimension of 1 is broadcast, any other mismatch is a ValueError.
            nr = numel(rows);
            nc = numel(cols);
            [sr, sc] = size(src);
            if (sr ~= nr && sr ~= 1) || (sc ~= nc && sc ~= 1)
                error('nuga:ValueError', 'could not broadcast input array from shape (%d,%d) into shape (%d,%d)', ...
                    sr, sc, nr, nc);
            end
            if sr == 1 && nr ~= 1
                src = repmat(src, nr, 1);
            end
            if sc == 1 && nc ~= 1
                src = repmat(src, 1, nc);
            end
            m(rows, cols) = src;
        end

        function r = npSubtract(a, b)
            %NPSUBTRACT NumPy a - b of 1-D arrays (a length-1 operand broadcasts; other mismatches are a ValueError).
            a = a(:);
            b = b(:);
            if numel(a) ~= numel(b) && numel(a) ~= 1 && numel(b) ~= 1
                error('nuga:ValueError', 'operands could not be broadcast together with shapes (%d,) (%d,) ', ...
                    numel(a), numel(b));
            end
            r = a - b;
        end
    end
end
