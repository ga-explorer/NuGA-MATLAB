classdef WittCGaGeometricSpace < nuga.geometry.CGaGeometricSpaceCore
    %WITTCGAGEOMETRICSPACE CGA encoder/decoder over nuga.WittQuadraticSpace.minkowski(n + 2).
    %   Port of nuga.geometry.witt_cga.WittCGaGeometricSpace: conformal geometric algebra over
    %   the Witt Minkowski space whose basis holds one null pair followed by the Euclidean
    %   directions:
    %     row 1      e_o            (Python index 0, EO_INDEX)
    %     row 2      -e_inf         (Python index 1, NEG_EI_INDEX), with e_o . (-e_inf) = 1
    %     rows 3..   e_1, ..., e_n  (Python EUCLIDEAN_OFFSET = 2)
    %   The public API is the one of nuga.geometry.CanonicalCGaGeometricSpace, method for
    %   method. Only the coordinate layout differs, so this class reuses
    %   nuga.geometry.CGaGeometricSpaceCore and overrides the layout hooks, the encoders and
    %   the versor builders that write coordinates directly. Versors are nuga.WittSimilitude
    %   objects and decoded blades are nuga.geometry.WittCGaBladeComponents.
    %
    %   cga = nuga.geometry.WittCGaGeometricSpace.create(3);
    %   p = cga.point([1; 2; 3]);          % [1; -7; 1; 2; 3]
    %   s = cga.ipnsHyperSphere([0; 0; 0], 4.0);
    %   c = cga.decodeIpnsBlade(s);
    %
    %   g = nuga.geometry.WittCGaGeometricSpace(wittSpace, euclideanSpaceBase)

    properties (Constant, Hidden)
        EoIndex = 1             % row of e_o (Python EO_INDEX = 0)
        NegEiIndex = 2          % row of -e_inf (Python NEG_EI_INDEX = 1)
        EuclideanOffset = 2     % Euclidean coordinate i (1-based) is row EuclideanOffset + i
    end

    % =====================================================================
    methods (Static)
        function g = create(base, euclideanSpaceBase)
            %CREATE create(n), create(euclideanSpace), create(wittSpace) or create(witt, euclidean).
            if nargin < 1
                base = [];
            end
            if nargin < 2
                euclideanSpaceBase = [];
            end
            if isnumeric(base) && isscalar(base)
                n = double(base);
                g = nuga.geometry.WittCGaGeometricSpace(nuga.WittQuadraticSpace.minkowski(n + 2), ...
                    nuga.EuclideanQuadraticSpace.euclidean(n));
                return;
            end
            if isa(base, 'nuga.EuclideanQuadraticSpace')
                g = nuga.geometry.WittCGaGeometricSpace(nuga.WittQuadraticSpace.minkowski(base.Dimensions + 2), base);
                return;
            end
            if isempty(euclideanSpaceBase)
                if isempty(base)
                    % Python: None.dimensions
                    error('nuga:AttributeError', '''NoneType'' object has no attribute ''dimensions''');
                end
                euclideanSpaceBase = nuga.EuclideanQuadraticSpace.euclidean(base.Dimensions - 2);
            end
            g = nuga.geometry.WittCGaGeometricSpace(base, euclideanSpaceBase);
        end
    end

    methods
        % ------------------------------------------------------------------ construction
        function obj = WittCGaGeometricSpace(minkowskiSpaceBase, euclideanSpaceBase)
            %WITTCGAGEOMETRICSPACE CGA over a Witt space of signature (n + 1, 1) and its Euclidean base.
            obj@nuga.geometry.CGaGeometricSpaceCore();
            if nargin < 2
                error('nuga:TypeError', ['WittCGaGeometricSpace.__init__() missing required positional ' ...
                    'arguments: ''minkowski_space_base'' and ''euclidean_space_base''']);
            end
            if isempty(minkowskiSpaceBase) || isempty(euclideanSpaceBase)
                error('nuga:ValueError', 'Spaces cannot be None.');
            end
            if minkowskiSpaceBase.NegativeDimensions ~= 1 || minkowskiSpaceBase.PositiveDimensions < 2
                error('nuga:RuntimeError', '%s', ...
                    ['The Witt space must have signature (n + 1, 1) with n ' char(8805) ' 1.']);
            end
            if minkowskiSpaceBase.Dimensions - 2 ~= euclideanSpaceBase.Dimensions
                error('nuga:RuntimeError', 'Minkowski space dimensions must be Euclidean dimensions + 2.');
            end
            obj.MinkowskiSpaceBase = minkowskiSpaceBase;
            obj.EuclideanSpaceBase = euclideanSpaceBase;
            dim = minkowskiSpaceBase.Dimensions;
            eo = zeros(dim, 1);
            eo(1) = 1.0;
            obj.CgaEoVector = eo;
            obj.CgaEoNegVector = -eo;
            eiNeg = zeros(dim, 1);
            eiNeg(2) = 1.0;
            obj.CgaEiNegVector = eiNeg;
            obj.CgaEi = minkowskiSpaceBase.vector(-eiNeg);
        end

        function s = toString(obj)
            %TOSTRING Python repr: WittCGaGeometricSpace(n=<n>).
            s = sprintf('WittCGaGeometricSpace(n=%d)', obj.EuclideanSpaceBase.Dimensions);
        end

        function disp(obj)
            %DISP Print toString.
            if isscalar(obj)
                fprintf('%s\n', obj.toString());
            else
                builtin('disp', obj);
            end
        end

        % ------------------------------------------------------------------ basic blades
        function r = getCgaEuclideanPart(obj, cgaBlade)
            %GETCGAEUCLIDEANPART Rows 3..n+2 of the basis, re-orthonormalized in the Euclidean metric.
            if cgaBlade.SubspaceDimensions == 0
                r = obj.EuclideanSpaceBase.scalar(cgaBlade.Weight);
                return;
            end
            n = obj.EuclideanSpaceBase.Dimensions;
            q = cgaBlade.BasisMatrix;
            basis = q(3:min(2 + n, size(q, 1)), :);
            r = obj.EuclideanSpaceBase.subspace(basis, cgaBlade.Weight, false);
        end

        function r = eo(obj, weight)
            %EO The origin vector e_o = e_0 (times weight, default 1).
            if nargin < 2
                weight = 1.0;
            end
            v = zeros(obj.Dim, 1);
            v(1) = 1.0;
            r = obj.Space.vector(v, 'Weight', weight);
        end

        function r = ei(obj, weight)
            %EI The infinity vector e_inf = -e_1 (times weight, default 1).
            if nargin < 2
                weight = 1.0;
            end
            v = zeros(obj.Dim, 1);
            v(2) = -1.0;
            r = obj.Space.vector(v, 'Weight', weight);
        end

        function r = euclideanPseudoscalar(obj, weight)
            %EUCLIDEANPSEUDOSCALAR The Euclidean pseudoscalar e_2 ^ ... ^ e_{n+1} (times weight).
            if nargin < 2
                weight = 1.0;
            end
            dim = obj.Dim;
            n = dim - 2;
            basis = zeros(dim, n);
            for i = 1:n
                basis(2 + i, i) = 1.0;
            end
            r = obj.Space.subspace(basis, weight, true);
        end

        function r = euclideanSubspace(obj, euclideanDirection, setUnitWeight)
            %EUCLIDEANSUBSPACE Embeds a Euclidean blade: its basis goes into the Euclidean rows.
            if nargin < 3
                setUnitWeight = false;
            end
            if isempty(euclideanDirection)
                error('nuga:ValueError', 'euclidean_direction');
            end
            basisE = euclideanDirection.BasisMatrix;
            k = euclideanDirection.SubspaceDimensions;
            if setUnitWeight
                weight = 1.0;
            else
                weight = euclideanDirection.Weight;
            end
            if k == 0
                r = obj.Space.scalar(weight);
                return;
            end
            dim = obj.Dim;
            n = size(basisE, 1);
            m = zeros(dim, k);
            m = nuga.geometry.CGaGeometricSpaceCore.npAssign(m, 3:min(2 + n, dim), 1:k, basisE);
            r = obj.Space.subspace(m, weight, true);
        end

        function r = point(obj, vgaPoint, weight)
            %POINT The null vector e_o + p + |p|^2/2 e_inf = [1; -|p|^2/2; p] (times weight, default 1).
            if nargin < 3
                weight = 1.0;
            end
            r = obj.Space.vector(obj.conformalVector(obj.checkPoint(vgaPoint), 0.0), 'Weight', weight);
        end

        function r = ipnsHyperSphere(obj, p, squaredRadius, weight)
            %IPNSHYPERSPHERE sigma = e_o + c + (|c|^2 - rho^2)/2 e_inf.
            if nargin < 4
                weight = 1.0;
            end
            if isempty(p)
                error('nuga:ValueError', 'p');
            end
            pv = obj.checkPoint(p);
            if ~isfinite(squaredRadius)
                error('nuga:ValueError', 'Squared radius must be finite.');
            end
            r = obj.Space.vector(obj.conformalVector(pv, squaredRadius), 'Weight', weight);
        end

        function r = ipnsHyperPlane(obj, normal, distance, weight)
            %IPNSHYPERPLANE pi = n + delta e_inf = [0; -delta; n]: the points with n . x = delta.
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
            v = obj.writeIpnsPlane(zeros(dim, 1), nv, distance, dim);
            r = obj.Space.vector(v, 'Weight', weight);
        end

        function r = opnsRoundSeed(obj, p, squaredRadius, weight)
            %OPNSROUNDSEED S = e_o + p + (|p|^2 + rho^2)/2 e_inf.
            if nargin < 4
                weight = 1.0;
            end
            if isempty(p)
                error('nuga:ValueError', 'p');
            end
            r = obj.Space.vector(obj.conformalVector(obj.checkPoint(p), -squaredRadius), 'Weight', weight);
        end

        % ------------------------------------------------------------------ OPNS / IPNS encoders
        function r = opnsDirection(obj, attitude, weight)
            %OPNSDIRECTION E ^ e_inf: the last column is e_1 = -e_inf, so the weight is negated.
            if nargin < 3
                weight = 1.0;
            end
            dim = obj.Dim;
            n = dim - 2;
            k = attitude.SubspaceDimensions;
            m = zeros(dim, k + 1);
            m = nuga.geometry.CGaGeometricSpaceCore.npAssign(m, 3:dim, 1:k, ...
                nuga.geometry.CGaGeometricSpaceCore.headRows(attitude.BasisMatrix, n));
            m(2, k + 1) = 1.0;
            r = obj.Space.subspace(m, -weight * attitude.Weight, true);
        end

        function r = opnsFlat(obj, center, attitude, weight)
            %OPNSFLAT p ^ E ^ e_inf: the last column is -e_1 = e_inf.
            if nargin < 4
                weight = 1.0;
            end
            if isempty(center) || isempty(attitude)
                error('nuga:ValueError', 'center/attitude');
            end
            dim = obj.Dim;
            n = dim - 2;
            k = attitude.SubspaceDimensions;
            m = zeros(dim, k + 2);
            m(:, 1) = obj.conformalVector(nuga.geometry.Vectors.vec(center), 0.0);
            m = nuga.geometry.CGaGeometricSpaceCore.npAssign(m, 3:dim, 2:k + 1, ...
                nuga.geometry.CGaGeometricSpaceCore.headRows(attitude.BasisMatrix, n));
            m(2, k + 2) = -1.0;
            r = obj.Space.subspace(m, attitude.Weight * weight, false);
        end

        function r = ipnsFlatFromNormal(obj, signedDistance, normal, weight)
            %IPNSFLATFROMNORMAL C# IpnsFlat(signedDistance, normal, weight).
            %   The distance shifts only the first normal hyperplane.
            if nargin < 4
                weight = 1.0;
            end
            if isempty(normal)
                error('nuga:ValueError', 'normal');
            end
            dim = obj.Dim;
            n = dim - 2;
            k = normal.SubspaceDimensions;
            if k == 0
                r = obj.Space.scalar(weight * normal.Weight);
                return;
            end
            m = zeros(dim, k);
            m = nuga.geometry.CGaGeometricSpaceCore.npAssign(m, 3:dim, 1:k, ...
                nuga.geometry.CGaGeometricSpaceCore.headRows(normal.BasisMatrix, n));
            m(2, 1) = -signedDistance;
            r = obj.Space.subspace(m, normal.Weight * weight, false);
        end

        % ------------------------------------------------------------------ musical isomorphism
        function m = musicalIsomorphismMatrix(obj)
            %MUSICALISOMORPHISMMATRIX Swaps e_0 and e_1 (e_o -> -e_inf, e_inf -> -e_o); identity on the Euclidean block.
            dim = obj.Dim;
            m = zeros(dim, dim);
            m(1, 2) = 1.0;
            m(2, 1) = 1.0;
            for i = 3:dim
                m(i, i) = 1.0;
            end
        end

        function s = musicalIsomorphism(obj)
            %MUSICALISOMORPHISM A single metric reflection in e_0 - e_1.
            dim = obj.Dim;
            normals = zeros(dim, 1);
            normals(1, 1) = 1.0;
            normals(2, 1) = -1.0;
            s = obj.Space.similitude(normals);
        end

        % ------------------------------------------------------------------ versors with their own layout
        function s = translation(obj, vgaTranslationVector)
            %TRANSLATION Translation by a Euclidean vector (identity below the geometric tolerance).
            if isempty(vgaTranslationVector)
                error('nuga:ValueError', 'vga_translation_vector');
            end
            a = nuga.geometry.Vectors.vec(vgaTranslationVector);
            if numel(a) ~= obj.Dim - 2
                error('nuga:ValueError', 'Translation vector must have dimension %d.', obj.Dim - 2);
            end
            dim = obj.Dim;
            aNorm = norm(a);
            if aNorm < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            n = dim - 2;
            direction = a(1:n) / aNorm;
            normals = obj.writeTranslationPair(zeros(dim, 2), 1, dim, direction, aNorm);
            s = obj.Space.similitude(normals);
        end

        function s = transversion(obj, vgaTransversionVector)
            %TRANSVERSION K_v: the plane v^ (applied second) and the sphere v^ - |v| e_o (applied first).
            if isempty(vgaTransversionVector)
                error('nuga:ValueError', 'vga_transversion_vector');
            end
            a = nuga.geometry.Vectors.vec(vgaTransversionVector);
            if numel(a) ~= obj.Dim - 2
                error('nuga:ValueError', 'Transversion vector must have dimension %d.', obj.Dim - 2);
            end
            dim = obj.Dim;
            vNorm = norm(a);
            if vNorm < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            n = dim - 2;
            normals = [zeros(2, 2); a / vNorm, a / vNorm];
            normals(1, 2) = -vNorm;
            s = obj.Space.similitude(normals);
        end

        function s = scaling(obj, centerOrFactor, scalingFactor)
            %SCALING scaling(s) about the origin or scaling(center, s): reflections in two concentric spheres.
            dim = obj.Dim;
            n = dim - 2;
            hasCenter = nargin >= 3 && ~isempty(scalingFactor);
            if ~hasCenter
                sc = nuga.geometry.CGaGeometricSpaceCore.toFloat(centerOrFactor);
                center = [];
            else
                if isempty(centerOrFactor)
                    error('nuga:ValueError', 'center');
                end
                sc = nuga.geometry.CGaGeometricSpaceCore.toFloat(scalingFactor);
            end
            if ~(sc > 0.0) || ~isfinite(sc)
                error('nuga:ValueError', 'Scale must be positive and finite.');
            end
            if hasCenter
                center = nuga.geometry.Vectors.vec(centerOrFactor);
                if numel(center) ~= n
                    error('nuga:ValueError', 'Center dimension must match the Euclidean base space (%d).', n);
                end
            end
            if abs(sc - 1.0) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            normals = obj.writeDilationPair(zeros(dim, 2), 1, dim, center, sc);
            s = obj.Space.similitude(normals);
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
            m(3:2 + nEuclid, 1:k) = normalsE;
            j = k + 1;
            if needsDilation
                m = obj.writeDilationPair(m, j, dim, [], absScale);
                j = j + 2;
            end
            if needsInversion
                m = obj.writeOriginReflectionPair(m, j, dim);
            end
            s = obj.Space.similitude(m);
        end

        function s = euclideanRotation(obj, euclideanRotation)
            %EUCLIDEANROTATION Embeds an n x n rotation matrix (identity on e_0, e_1).
            if isempty(euclideanRotation)
                error('nuga:ValueError', 'euclidean_rotation');
            end
            dim = obj.Dim;
            n = dim - 2;
            r = double(euclideanRotation);
            if ~isequal(size(r), [n, n])
                error('nuga:ValueError', 'Rotation matrix must match Euclidean dimensions.');
            end
            m = zeros(dim, dim);
            m(1, 1) = 1.0;
            m(2, 2) = 1.0;
            m(3:end, 3:end) = r;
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
            m = obj.writeIpnsPlane(zeros(dim, 1), nv, 0.0, dim);
            s = obj.Space.similitude(m);
        end

        function s = originReflection(obj)
            %ORIGINREFLECTION Reflections in e_0 + e_1 and e_0 - e_1: together x -> -x.
            dim = obj.Dim;
            m = obj.writeOriginReflectionPair(zeros(dim, 2), 1, dim);
            s = obj.Space.similitude(m);
        end

        function s = loxodromicTransformation(obj, a, b, factor)
            %LOXODROMICTRANSFORMATION Same two overloads as the canonical space.
            %   loxodromicTransformation(sourcePoint, sinkPoint, dilationRotationFactor):
            %   hyperbolic map with fixed points a and b.
            %   loxodromicTransformation(translationDir, translationDist, scalingFactor):
            %   x -> s x + d w (b is a scalar).
            if isempty(b) || isscalar(b)
                % np.ndim(b) == 0 (Python None also takes this path and fails in float())
                s = obj.loxodromicDilationTranslation(a, nuga.geometry.CGaGeometricSpaceCore.toFloat(b), factor);
                return;
            end
            if isempty(a)
                error('nuga:ValueError', 'points');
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
            m(1, 1) = alpha - beta;
            m(2, 1) = -0.5 * (alpha * aSq - beta * bSq);
            m(1, 2) = 0.0;
            m(2, 2) = -0.5 * (aSq - bSq);
            for i = 1:n
                m(2 + i, 1) = alpha * av(i) - beta * bv(i);
                m(2 + i, 2) = av(i) - bv(i);
            end
            s = obj.Space.similitude(m);
        end

        function s = hyperPlaneReflection(obj, euclideanNormal, originDistance)
            %HYPERPLANEREFLECTION Reflection in the hyperplane n . x = delta.
            if isempty(euclideanNormal)
                error('nuga:ValueError', 'euclidean_normal');
            end
            dim = obj.Dim;
            n = dim - 2;
            nv = nuga.geometry.Vectors.vec(euclideanNormal);
            if numel(nv) ~= n
                error('nuga:ValueError', 'Normal dimension must be %d.', n);
            end
            m = obj.writeIpnsPlane(zeros(dim, 1), nv, originDistance, dim);
            s = obj.Space.similitude(m);
        end

        function s = pointReflection(obj, euclideanPoint)
            %POINTREFLECTION Reflection in a point (n hyperplanes through it).
            if isempty(euclideanPoint)
                error('nuga:ValueError', 'euclidean_point');
            end
            dim = obj.Dim;
            n = dim - 2;
            p = nuga.geometry.Vectors.vec(euclideanPoint);
            if numel(p) ~= n
                error('nuga:ValueError', 'Point dimension must be %d.', n);
            end
            m = zeros(dim, n);
            for i = 1:n
                m(2 + i, i) = 1.0;
                m(2, i) = -p(i);
            end
            s = obj.Space.similitude(m);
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
            m(:, 1) = obj.writeIpnsPlane(m(:, 1), nv, originDistance, dim);
            direction = t(1:n) / tNorm;
            m = obj.writeTranslationPair(m, 2, dim, direction, tNorm);
            s = obj.Space.similitude(m);
        end

        % ------------------------------------------------------------------ decoder helpers (public)
        function w = decodeIpnsHyperSphereWeight(obj, b) %#ok<INUSL>
            %DECODEIPNSHYPERSPHEREWEIGHT |e_o coefficient| of an IPNS hypersphere (first coordinate).
            v = double(b.toVector());
            w = abs(v(1));
        end
    end

    % =====================================================================
    % Layout hooks and internal helpers (Python private members).
    methods (Hidden)
        function w = eoCoefficient(obj, v) %#ok<INUSL>
            %EOCOEFFICIENT The e_o coefficient of a CGA vector: its first coordinate.
            w = v(1);
        end

        function e = euclideanCoordinates(obj, v)
            %EUCLIDEANCOORDINATES Coordinates 3..n+2 of a CGA vector.
            n = obj.EuclideanSpaceBase.Dimensions;
            v = double(v);
            e = v(3:min(2 + n, numel(v)));
            e = e(:);
        end

        function name = componentsType(obj) %#ok<MANU>
            %COMPONENTSTYPE Class name of the blade components (Python class attribute _components).
            name = 'nuga.geometry.WittCGaBladeComponents';
        end

        function v = conformalVector(obj, center, squaredRadius)
            %CONFORMALVECTOR [1; -(|c|^2 - rho^2)/2; c]: the point for rho^2 = 0, an IPNS sphere otherwise.
            v = nuga.geometry.WittCGaGeometricSpace.writeConformal(zeros(obj.Dim, 1), center, squaredRadius);
        end

        function pv = checkPoint(obj, p, name)
            %CHECKPOINT vec(p), with a ValueError unless it has n entries.
            if nargin < 3
                name = 'Point';
            end
            nEuclid = obj.Dim - 2;
            pv = nuga.geometry.Vectors.vec(p);
            if numel(pv) ~= nEuclid
                error('nuga:ValueError', '%s dimension must be %d to match the Euclidean subspace of this Minkowski space.', ...
                    name, nEuclid);
            end
        end

        function [col, c] = centerColumn(obj, center, extra)
            %CENTERCOLUMN Column e_o + c + (|c|^2 + extra)/2 e_inf (conformalVector(c, -extra)) and the centre.
            if nargin < 3
                extra = 0.0;
            end
            c = nuga.geometry.Vectors.vec(center);
            col = obj.conformalVector(c, -extra);
        end

        function m = translatedColumns(obj, c, a)
            %TRANSLATEDCOLUMNS WriteTranslatedBasisToSpan: columns [0; -(c . a_i); a_i].
            dim = obj.Dim;
            n = dim - 2;
            k = size(a, 2);
            m = zeros(dim, k);
            if k > 0 && (size(a, 1) < n || numel(c) < n)
                idx = min(size(a, 1), numel(c));
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', idx, idx);
            end
            for col = 1:k
                dot = 0.0;
                for i = 1:n
                    ai = a(i, col);
                    m(2 + i, col) = ai;
                    dot = dot + c(i) * ai;
                end
                m(1, col) = 0.0;
                m(2, col) = -dot;
            end
        end

        % ------------------------------------------------------------------ column writers
        function col = writeIpnsSphere(obj, col, center, radiusSquared, dim) %#ok<INUSD,INUSL>
            %WRITEIPNSSPHERE writeConformal(col, center, radiusSquared); an empty centre is the origin. Returns col.
            col = nuga.geometry.WittCGaGeometricSpace.writeConformal(col, center, radiusSquared);
        end

        function col = writeIpnsPlane(obj, col, normal, distance, dim) %#ok<INUSD,INUSL>
            %WRITEIPNSPLANE [0; -delta; n] into col. Returns col.
            col(1) = 0.0;
            col(2) = -distance;
            if 2 + numel(normal) > numel(col)
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', numel(col), numel(col));
            end
            for i = 1:numel(normal)
                col(2 + i) = normal(i);
            end
        end

        function m = writeRotationPair(obj, m, j, dim, u, v, cosHalf, sinHalf, pivot) %#ok<INUSL>
            %WRITEROTATIONPAIR Columns j = cos(t/2) u + sin(t/2) v and j+1 = u, as planes through pivot.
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
                m(2 + i, j) = mi;
                m(2 + i, j + 1) = ui;
                if hasPivot
                    mDot = mDot + mi * pivot(i);
                    uDot = uDot + ui * pivot(i);
                end
            end
            m(1, j) = 0.0;
            m(2, j) = -mDot;
            m(1, j + 1) = 0.0;
            m(2, j + 1) = -uDot;
        end

        function m = writeRotationPair3d(obj, m, j, dim, u, v, cosHalf, sinHalf, uDotPivot, vDotPivot) %#ok<INUSL>
            %WRITEROTATIONPAIR3D 3D rotation pair with precomputed pivot products (j 1-based). Returns m.
            for i = 1:3
                m(2 + i, j) = cosHalf * u(i) + sinHalf * v(i);
                m(2 + i, j + 1) = u(i);
            end
            mDot = cosHalf * uDotPivot + sinHalf * vDotPivot;
            m(1, j) = 0.0;
            m(2, j) = -mDot;
            m(1, j + 1) = 0.0;
            m(2, j + 1) = -uDotPivot;
        end

        function m = writeTranslationPair(obj, m, j, dim, unitDirection, distance)
            %WRITETRANSLATIONPAIR Two parallel planes distance/2 apart (j 1-based). Returns m.
            col0 = obj.writeIpnsPlane(zeros(dim, 1), unitDirection, 0.0, dim);
            col1 = obj.writeIpnsPlane(zeros(dim, 1), unitDirection, -0.5 * distance, dim);
            m(:, j) = col0;
            m(:, j + 1) = col1;
        end

        function m = writeOriginReflectionPair(obj, m, j, dim) %#ok<INUSD,INUSL>
            %WRITEORIGINREFLECTIONPAIR Reflections in e_0 + e_1 and e_0 - e_1: together x -> -x. Returns m.
            m(1, j) = 1.0;
            m(2, j) = 1.0;
            m(1, j + 1) = 1.0;
            m(2, j + 1) = -1.0;
        end

        function s = minkowskiInner(obj, x, y, dim) %#ok<INUSL>
            %MINKOWSKIINNER x . y in the Witt metric [[0, 1], [1, 0]] + I.
            s = x(1) * y(2) + x(2) * y(1);
            for i = 3:dim
                s = s + x(i) * y(i);
            end
        end

        function s = sim(obj, normals)
            %SIM WittSimilitude of the normals with scale 1.
            s = nuga.WittSimilitude(obj.Space, normals, 1.0);
        end

        % ------------------------------------------------------------------ decoder helpers
        function q = pointVector(obj, point)
            %POINTVECTOR The unit-weight conformal point [1; -|p|^2/2; p].
            p = nuga.geometry.Vectors.vec(point);
            n = obj.EuclideanSpaceBase.Dimensions;
            if numel(p) ~= n
                error('nuga:ValueError', 'Point dimension must be %d.', n);
            end
            q = obj.conformalVector(p, 0.0);
        end

        function n = nullSquaredNorms(obj) %#ok<MANU>
            %NULLSQUAREDNORMS Euclidean squared norms of the coordinates of [e_o, e_inf].
            n = [1.0, 1.0];
        end

        function m = fromNullCoordinates(obj, euclidean, weights, infinities) %#ok<INUSL>
            %FROMNULLCOORDINATES Columns w*e_o + v + s*e_inf in the coordinates [e_o, -e_inf, v].
            m = [weights; -infinities; euclidean];
        end

        function [euclidean, weights, infinities] = toNullCoordinates(obj, basis) %#ok<INUSL>
            %TONULLCOORDINATES Euclidean parts and coefficients of e_o and e_inf of the columns.
            euclidean = basis(3:end, :);
            weights = basis(1, :);
            infinities = -basis(2, :);
        end

        function s = euclideanNormOfVector(obj, b)
            %EUCLIDEANNORMOFVECTOR Norm of the Euclidean coordinates of a CGA vector.
            v = double(b.toVector());
            sq = 0.0;
            for i = 1:obj.EuclideanSpaceBase.Dimensions
                vi = v(2 + i);
                sq = sq + vi * vi;
            end
            s = sqrt(sq);
        end

        function tf = isEiWedgeZero(obj, b)
            %ISEIWEDGEZERO inf ^ X = 0: the residual |e_1 - Q Q' e_1| of the orthonormal basis Q.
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
            r = zeros(dim, 1);
            r(2) = 1.0;
            for j = 1:k
                c = q(2, j);
                if c == 0.0
                    continue;
                end
                r = r - c * q(:, j);
            end
            resSq = 0.0;
            for i = 1:dim
                resSq = resSq + r(i) * r(i);
            end
            tf = sqrt(resSq) <= obj.Tolerances.Geometric;
        end

        function tf = isEiContractionZero(obj, b)
            %ISEICONTRACTIONZERO inf _| X = 0: <q_j, e_1> = q_j0 for every basis column.
            k = b.SubspaceDimensions;
            if k == 0 || b.Weight == 0.0
                tf = true;
                return;
            end
            q = b.BasisMatrix;
            s = 0.0;
            for j = 1:k
                c = q(1, j);
                s = s + c * c;
            end
            tf = sqrt(s) <= obj.Tolerances.Geometric;
        end

        function normal = ipnsHyperPlaneVgaNormalCore(obj, s)
            %IPNSHYPERPLANEVGANORMALCORE Euclidean normal (signed) of the IPNS hyperplane coordinates s.
            n = obj.EuclideanSpaceBase.Dimensions;
            s = double(s);
            d = s(3:min(2 + n, numel(s)));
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
            %IPNSHYPERPLANECENTERCORE Foot point of pi = [0; -delta; n] (q = origin when no probe).
            n = obj.EuclideanSpaceBase.Dimensions;
            e = s(3:2 + n);
            nSq = 0.0;
            for i = 1:n
                nSq = nSq + e(i) * e(i);
            end
            delta = -s(2);
            if ~(sqrt(nSq) > obj.Tolerances.Zero * max(1.0, abs(delta)))
                error('nuga:RuntimeError', 'Degenerate hyperplane: zero Euclidean normal component.');
            end
            if isempty(probePoint)
                f = delta / nSq;
                c = zeros(n, 1);
                for i = 1:n
                    c(i) = f * e(i);
                end
                return;
            end
            q = nuga.geometry.Vectors.vec(probePoint);
            if numel(q) ~= n
                error('nuga:ValueError', 'Probe point dimension must be %d.', n);
            end
            nDotQ = 0.0;
            for i = 1:n
                nDotQ = nDotQ + e(i) * q(i);
            end
            g = (nDotQ - delta) / nSq;
            c = zeros(n, 1);
            for i = 1:n
                c(i) = q(i) - g * e(i);
            end
        end

        function [ok, w, center, sqR] = tryDecodeIpnsHyperSphereCore(obj, s)
            %TRYDECODEIPNSHYPERSPHERECORE sigma = w(e_o + c - (|c|^2 - rho^2)/2 e_1): w = s_0, c = s_E / w, rho^2 = |c|^2 + 2 s_1 / w.
            %   ok is false when w is not significant.
            n = obj.EuclideanSpaceBase.Dimensions;
            w = s(1);
            center = zeros(n, 1);
            if ~nuga.geometry.CGaGeometricSpaceCore.isOriginWeightSignificant(w, s)
                ok = false;
                sqR = 0.0;
                return;
            end
            scale = 1.0 / w;
            cSq = 0.0;
            for i = 1:n
                ci = s(2 + i) * scale;
                center(i) = ci;
                cSq = cSq + ci * ci;
            end
            rSq = cSq + 2.0 * s(2) * scale;
            if abs(rSq) <= obj.Tolerances.Zero * max(1.0, cSq)
                sqR = 0.0;
            else
                sqR = rSq;
            end
            ok = true;
        end
    end

    methods (Static, Hidden)
        function col = writeConformal(col, center, squaredRadius)
            %WRITECONFORMAL WriteConformalToSpan: [1; -(|c|^2 - rho^2)/2; c] into col. Returns col.
            if 2 + numel(center) > numel(col)
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', numel(col), numel(col));
            end
            cSq = 0.0;
            for i = 1:numel(center)
                ci = center(i);
                col(2 + i) = ci;
                cSq = cSq + ci * ci;
            end
            col(1) = 1.0;
            col(2) = -0.5 * (cSq - squaredRadius);
        end
    end
end
