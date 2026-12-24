classdef (Hidden) CGaComparisonBackend < handle
    %CGACOMPARISONBACKEND Common adapter of the CGA implementation comparison (port of the private _CGaBackend).
    %   Every call delegates to the wrapped geometric space (Space). Python's adapter forwards
    %   the conversions, containment / distance queries and the versors with identical names
    %   through __getattr__; here each of them is an explicit one-line method. The adapter only
    %   adds the coordinate conversions (abstract here, see CGaComparisonCanonicalBackend and
    %   CGaComparisonWittBackend) and the small renamings the C# abstract class uses (scalingAbout,
    %   rotationInPlane and so on).
    %
    %   Internal helper of nuga.validations.CGaImplementationComparisonEvaluator (Hidden class).
    %   Point lists are n x k matrices (columns) or cell arrays of vectors.

    properties (SetAccess = protected)
        Name = ''       % backend name ('Canonical' or 'Witt'), Python class attribute name
        Space           % the wrapped CGA geometric space
    end

    methods
        function obj = CGaComparisonBackend(space)
            %CGACOMPARISONBACKEND Adapter over a CGA geometric space.
            obj.Space = space;
        end

        % --- coordinates (overridden) ---------------------------------------------------------
        function r = toCanonicalVector(obj, v) %#ok<STOUT,INUSD>
            %TOCANONICALVECTOR Conformal vector in canonical (e_1..e_n, e_+, e_-) coordinates.
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function r = fromCanonicalVector(obj, v) %#ok<STOUT,INUSD>
            %FROMCANONICALVECTOR Conformal vector from canonical coordinates to this layout.
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function r = toEuclidean(obj, conformal) %#ok<STOUT,INUSD>
            %TOEUCLIDEAN Euclidean point of a conformal point vector.
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function r = toCanonicalBlade(obj, blade) %#ok<STOUT,INUSD>
            %TOCANONICALBLADE The blade in the canonical Minkowski space.
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function r = canonicalSimilarityMatrix(obj, versor) %#ok<STOUT,INUSD>
            %CANONICALSIMILARITYMATRIX Similarity matrix of a versor in canonical coordinates.
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        % --- encoding -------------------------------------------------------------------------
        function r = point(obj, x)
            %POINT Space.point(x).
            r = obj.Space.point(x);
        end

        function r = ipnsHyperSphere(obj, center, squaredRadius)
            %IPNSHYPERSPHERE Space.ipnsHyperSphere(center, squaredRadius).
            r = obj.Space.ipnsHyperSphere(center, squaredRadius);
        end

        function r = ipnsHyperPlane(obj, normal, distance)
            %IPNSHYPERPLANE Space.ipnsHyperPlane(normal, distance).
            r = obj.Space.ipnsHyperPlane(normal, distance);
        end

        function r = opnsDirection(obj, attitude)
            %OPNSDIRECTION Space.opnsDirection(attitude).
            r = obj.Space.opnsDirection(attitude);
        end

        function r = ipnsDirection(obj, attitude)
            %IPNSDIRECTION Space.ipnsDirection(attitude).
            r = obj.Space.ipnsDirection(attitude);
        end

        function r = opnsFlat(obj, center, attitude)
            %OPNSFLAT Space.opnsFlat(center, attitude).
            r = obj.Space.opnsFlat(center, attitude);
        end

        function r = ipnsFlat(obj, center, attitude)
            %IPNSFLAT Space.ipnsFlat(center, attitude).
            r = obj.Space.ipnsFlat(center, attitude);
        end

        function r = ipnsFlatFromNormal(obj, signedDistance, normal)
            %IPNSFLATFROMNORMAL Space.ipnsFlatFromNormal(signedDistance, normal).
            r = obj.Space.ipnsFlatFromNormal(signedDistance, normal);
        end

        function r = opnsTangent(obj, center, attitude)
            %OPNSTANGENT Space.opnsTangent(center, attitude).
            r = obj.Space.opnsTangent(center, attitude);
        end

        function r = ipnsTangent(obj, center, attitude)
            %IPNSTANGENT Space.ipnsTangent(center, attitude).
            r = obj.Space.ipnsTangent(center, attitude);
        end

        function r = opnsRound(obj, center, attitude, squaredRadius)
            %OPNSROUND Space.opnsRound(center, attitude, squaredRadius).
            r = obj.Space.opnsRound(center, attitude, squaredRadius);
        end

        function r = ipnsRound(obj, center, attitude, squaredRadius)
            %IPNSROUND Space.ipnsRound(center, attitude, squaredRadius).
            r = obj.Space.ipnsRound(center, attitude, squaredRadius);
        end

        function r = opnsFlatFromPoints(obj, points)
            %OPNSFLATFROMPOINTS Space.opnsFlatFromPoints(EuclideanSpaceBase, points{:}).
            p = nuga.validations.CGaComparisonBackend.pointCells(points);
            r = obj.Space.opnsFlatFromPoints(obj.Space.EuclideanSpaceBase, p{:});
        end

        function r = ipnsFlatFromPoints(obj, points)
            %IPNSFLATFROMPOINTS Space.ipnsFlatFromPoints(EuclideanSpaceBase, points{:}).
            p = nuga.validations.CGaComparisonBackend.pointCells(points);
            r = obj.Space.ipnsFlatFromPoints(obj.Space.EuclideanSpaceBase, p{:});
        end

        function r = opnsRealRound(obj, points)
            %OPNSREALROUND Space.opnsRealRound(EuclideanSpaceBase, points{:}).
            p = nuga.validations.CGaComparisonBackend.pointCells(points);
            r = obj.Space.opnsRealRound(obj.Space.EuclideanSpaceBase, p{:});
        end

        function r = opnsImaginaryRound(obj, points)
            %OPNSIMAGINARYROUND Space.opnsImaginaryRound(EuclideanSpaceBase, points{:}).
            p = nuga.validations.CGaComparisonBackend.pointCells(points);
            r = obj.Space.opnsImaginaryRound(obj.Space.EuclideanSpaceBase, p{:});
        end

        function r = ipnsRealRound(obj, points)
            %IPNSREALROUND Space.ipnsRealRound(EuclideanSpaceBase, points{:}).
            p = nuga.validations.CGaComparisonBackend.pointCells(points);
            r = obj.Space.ipnsRealRound(obj.Space.EuclideanSpaceBase, p{:});
        end

        function r = ipnsImaginaryRound(obj, points)
            %IPNSIMAGINARYROUND Space.ipnsImaginaryRound(EuclideanSpaceBase, points{:}).
            p = nuga.validations.CGaComparisonBackend.pointCells(points);
            r = obj.Space.ipnsImaginaryRound(obj.Space.EuclideanSpaceBase, p{:});
        end

        % --- blade algebra / classification / decoding ------------------------------------------
        function r = dual(obj, blade) %#ok<INUSL>
            %DUAL blade.gaDual().
            r = blade.gaDual();
        end

        function r = times(obj, blade, scalar) %#ok<INUSL>
            %TIMES blade.times(scalar) (Python method name kept).
            r = blade.times(scalar);
        end

        function v = bladeVector(obj, blade) %#ok<INUSL>
            %BLADEVECTOR blade.toVector().
            v = blade.toVector();
        end

        function k = getBladeKind(obj, blade)
            %GETBLADEKIND Space.getBladeKind(blade).
            k = obj.Space.getBladeKind(blade);
        end

        function tf = isOpnsFlat(obj, blade)
            %ISOPNSFLAT Space.isOpnsFlat(blade).
            tf = obj.Space.isOpnsFlat(blade);
        end

        function tf = isIpnsFlat(obj, blade)
            %ISIPNSFLAT Space.isIpnsFlat(blade).
            tf = obj.Space.isIpnsFlat(blade);
        end

        function d = decodeOpns(obj, blade)
            %DECODEOPNS Struct (Kind, Attitude, Center, SquaredRadius) of Space.decodeOpnsBlade(blade).
            d = nuga.validations.CGaComparisonBackend.decoded(obj.Space.decodeOpnsBlade(blade));
        end

        function d = decodeIpns(obj, blade)
            %DECODEIPNS Struct (Kind, Attitude, Center, SquaredRadius) of Space.decodeIpnsBlade(blade).
            d = nuga.validations.CGaComparisonBackend.decoded(obj.Space.decodeIpnsBlade(blade));
        end

        function w = decodeOpnsWeight(obj, blade)
            %DECODEOPNSWEIGHT Space.decodeOpnsBladeWeight(blade).
            w = obj.Space.decodeOpnsBladeWeight(blade);
        end

        function w = decodeIpnsWeight(obj, blade)
            %DECODEIPNSWEIGHT Space.decodeIpnsBladeWeight(blade).
            w = obj.Space.decodeIpnsBladeWeight(blade);
        end

        function r = normalizeOpns(obj, blade)
            %NORMALIZEOPNS Space.normalizeOpnsBlade(blade).
            r = obj.Space.normalizeOpnsBlade(blade);
        end

        function r = normalizeIpns(obj, blade)
            %NORMALIZEIPNS Space.normalizeIpnsBlade(blade).
            r = obj.Space.normalizeIpnsBlade(blade);
        end

        % --- conversions, containment, distances, versors: same names on the space ---------------
        function r = opnsDirectionToFlat(obj, varargin)
            %OPNSDIRECTIONTOFLAT Space.opnsDirectionToFlat(...).
            r = obj.Space.opnsDirectionToFlat(varargin{:});
        end

        function r = opnsDirectionToTangent(obj, varargin)
            %OPNSDIRECTIONTOTANGENT Space.opnsDirectionToTangent(...).
            r = obj.Space.opnsDirectionToTangent(varargin{:});
        end

        function r = opnsDirectionToRound(obj, varargin)
            %OPNSDIRECTIONTOROUND Space.opnsDirectionToRound(...).
            r = obj.Space.opnsDirectionToRound(varargin{:});
        end

        function r = opnsFlatToDirection(obj, varargin)
            %OPNSFLATTODIRECTION Space.opnsFlatToDirection(...).
            r = obj.Space.opnsFlatToDirection(varargin{:});
        end

        function r = opnsFlatToTangent(obj, varargin)
            %OPNSFLATTOTANGENT Space.opnsFlatToTangent(...).
            r = obj.Space.opnsFlatToTangent(varargin{:});
        end

        function r = opnsFlatToRound(obj, varargin)
            %OPNSFLATTOROUND Space.opnsFlatToRound(...).
            r = obj.Space.opnsFlatToRound(varargin{:});
        end

        function r = opnsTangentToDirection(obj, varargin)
            %OPNSTANGENTTODIRECTION Space.opnsTangentToDirection(...).
            r = obj.Space.opnsTangentToDirection(varargin{:});
        end

        function r = opnsTangentToFlat(obj, varargin)
            %OPNSTANGENTTOFLAT Space.opnsTangentToFlat(...).
            r = obj.Space.opnsTangentToFlat(varargin{:});
        end

        function r = opnsTangentToRound(obj, varargin)
            %OPNSTANGENTTOROUND Space.opnsTangentToRound(...).
            r = obj.Space.opnsTangentToRound(varargin{:});
        end

        function r = opnsRoundToDirection(obj, varargin)
            %OPNSROUNDTODIRECTION Space.opnsRoundToDirection(...).
            r = obj.Space.opnsRoundToDirection(varargin{:});
        end

        function r = opnsRoundToFlat(obj, varargin)
            %OPNSROUNDTOFLAT Space.opnsRoundToFlat(...).
            r = obj.Space.opnsRoundToFlat(varargin{:});
        end

        function r = opnsRoundToTangent(obj, varargin)
            %OPNSROUNDTOTANGENT Space.opnsRoundToTangent(...).
            r = obj.Space.opnsRoundToTangent(varargin{:});
        end

        function r = ipnsDirectionToFlat(obj, varargin)
            %IPNSDIRECTIONTOFLAT Space.ipnsDirectionToFlat(...).
            r = obj.Space.ipnsDirectionToFlat(varargin{:});
        end

        function r = ipnsDirectionToTangent(obj, varargin)
            %IPNSDIRECTIONTOTANGENT Space.ipnsDirectionToTangent(...).
            r = obj.Space.ipnsDirectionToTangent(varargin{:});
        end

        function r = ipnsDirectionToRound(obj, varargin)
            %IPNSDIRECTIONTOROUND Space.ipnsDirectionToRound(...).
            r = obj.Space.ipnsDirectionToRound(varargin{:});
        end

        function r = ipnsFlatToDirection(obj, varargin)
            %IPNSFLATTODIRECTION Space.ipnsFlatToDirection(...).
            r = obj.Space.ipnsFlatToDirection(varargin{:});
        end

        function r = ipnsFlatToTangent(obj, varargin)
            %IPNSFLATTOTANGENT Space.ipnsFlatToTangent(...).
            r = obj.Space.ipnsFlatToTangent(varargin{:});
        end

        function r = ipnsFlatToRound(obj, varargin)
            %IPNSFLATTOROUND Space.ipnsFlatToRound(...).
            r = obj.Space.ipnsFlatToRound(varargin{:});
        end

        function r = ipnsTangentToDirection(obj, varargin)
            %IPNSTANGENTTODIRECTION Space.ipnsTangentToDirection(...).
            r = obj.Space.ipnsTangentToDirection(varargin{:});
        end

        function r = ipnsTangentToFlat(obj, varargin)
            %IPNSTANGENTTOFLAT Space.ipnsTangentToFlat(...).
            r = obj.Space.ipnsTangentToFlat(varargin{:});
        end

        function r = ipnsTangentToRound(obj, varargin)
            %IPNSTANGENTTOROUND Space.ipnsTangentToRound(...).
            r = obj.Space.ipnsTangentToRound(varargin{:});
        end

        function r = ipnsRoundToDirection(obj, varargin)
            %IPNSROUNDTODIRECTION Space.ipnsRoundToDirection(...).
            r = obj.Space.ipnsRoundToDirection(varargin{:});
        end

        function r = ipnsRoundToFlat(obj, varargin)
            %IPNSROUNDTOFLAT Space.ipnsRoundToFlat(...).
            r = obj.Space.ipnsRoundToFlat(varargin{:});
        end

        function r = ipnsRoundToTangent(obj, varargin)
            %IPNSROUNDTOTANGENT Space.ipnsRoundToTangent(...).
            r = obj.Space.ipnsRoundToTangent(varargin{:});
        end

        function r = opnsRoundContainsPoint(obj, varargin)
            %OPNSROUNDCONTAINSPOINT Space.opnsRoundContainsPoint(...).
            r = obj.Space.opnsRoundContainsPoint(varargin{:});
        end

        function r = opnsFlatContainsPoint(obj, varargin)
            %OPNSFLATCONTAINSPOINT Space.opnsFlatContainsPoint(...).
            r = obj.Space.opnsFlatContainsPoint(varargin{:});
        end

        function r = opnsRoundDistanceToPoint(obj, varargin)
            %OPNSROUNDDISTANCETOPOINT Space.opnsRoundDistanceToPoint(...).
            r = obj.Space.opnsRoundDistanceToPoint(varargin{:});
        end

        function r = opnsFlatDistanceToPoint(obj, varargin)
            %OPNSFLATDISTANCETOPOINT Space.opnsFlatDistanceToPoint(...).
            r = obj.Space.opnsFlatDistanceToPoint(varargin{:});
        end

        function r = opnsTangentDistanceToPoint(obj, varargin)
            %OPNSTANGENTDISTANCETOPOINT Space.opnsTangentDistanceToPoint(...).
            r = obj.Space.opnsTangentDistanceToPoint(varargin{:});
        end

        function r = ipnsRoundContainsPoint(obj, varargin)
            %IPNSROUNDCONTAINSPOINT Space.ipnsRoundContainsPoint(...).
            r = obj.Space.ipnsRoundContainsPoint(varargin{:});
        end

        function r = ipnsFlatContainsPoint(obj, varargin)
            %IPNSFLATCONTAINSPOINT Space.ipnsFlatContainsPoint(...).
            r = obj.Space.ipnsFlatContainsPoint(varargin{:});
        end

        function r = ipnsRoundDistanceToPoint(obj, varargin)
            %IPNSROUNDDISTANCETOPOINT Space.ipnsRoundDistanceToPoint(...).
            r = obj.Space.ipnsRoundDistanceToPoint(varargin{:});
        end

        function r = ipnsFlatDistanceToPoint(obj, varargin)
            %IPNSFLATDISTANCETOPOINT Space.ipnsFlatDistanceToPoint(...).
            r = obj.Space.ipnsFlatDistanceToPoint(varargin{:});
        end

        function r = ipnsTangentDistanceToPoint(obj, varargin)
            %IPNSTANGENTDISTANCETOPOINT Space.ipnsTangentDistanceToPoint(...).
            r = obj.Space.ipnsTangentDistanceToPoint(varargin{:});
        end

        function r = translation(obj, varargin)
            %TRANSLATION Space.translation(...).
            r = obj.Space.translation(varargin{:});
        end

        function r = translationFromPoints(obj, varargin)
            %TRANSLATIONFROMPOINTS Space.translationFromPoints(...).
            r = obj.Space.translationFromPoints(varargin{:});
        end

        function r = transversion(obj, varargin)
            %TRANSVERSION Space.transversion(...).
            r = obj.Space.transversion(varargin{:});
        end

        function r = dilation(obj, varargin)
            %DILATION Space.dilation(...).
            r = obj.Space.dilation(varargin{:});
        end

        function r = hyperPlaneReflection(obj, varargin)
            %HYPERPLANEREFLECTION Space.hyperPlaneReflection(...).
            r = obj.Space.hyperPlaneReflection(varargin{:});
        end

        function r = originHyperPlaneReflection(obj, varargin)
            %ORIGINHYPERPLANEREFLECTION Space.originHyperPlaneReflection(...).
            r = obj.Space.originHyperPlaneReflection(varargin{:});
        end

        function r = pointReflection(obj, varargin)
            %POINTREFLECTION Space.pointReflection(...).
            r = obj.Space.pointReflection(varargin{:});
        end

        function r = originReflection(obj, varargin)
            %ORIGINREFLECTION Space.originReflection(...).
            r = obj.Space.originReflection(varargin{:});
        end

        function r = sphericalInversion(obj, varargin)
            %SPHERICALINVERSION Space.sphericalInversion(...).
            r = obj.Space.sphericalInversion(varargin{:});
        end

        function r = scaledRigidBodyMotion(obj, varargin)
            %SCALEDRIGIDBODYMOTION Space.scaledRigidBodyMotion(...).
            r = obj.Space.scaledRigidBodyMotion(varargin{:});
        end

        function r = circleReflection(obj, varargin)
            %CIRCLEREFLECTION Space.circleReflection(...).
            r = obj.Space.circleReflection(varargin{:});
        end

        function r = musicalIsomorphism(obj, varargin)
            %MUSICALISOMORPHISM Space.musicalIsomorphism(...).
            r = obj.Space.musicalIsomorphism(varargin{:});
        end

        function r = pgaGlideReflection(obj, varargin)
            %PGAGLIDEREFLECTION Space.pgaGlideReflection(...).
            r = obj.Space.pgaGlideReflection(varargin{:});
        end

        function r = pgaMotorToAlignPlanes(obj, varargin)
            %PGAMOTORTOALIGNPLANES Space.pgaMotorToAlignPlanes(...).
            r = obj.Space.pgaMotorToAlignPlanes(varargin{:});
        end

        function r = pgaTranslationFromPoints(obj, varargin)
            %PGATRANSLATIONFROMPOINTS Space.pgaTranslationFromPoints(...).
            r = obj.Space.pgaTranslationFromPoints(varargin{:});
        end

        function r = pgaRigidBodyMotion(obj, varargin)
            %PGARIGIDBODYMOTION Space.pgaRigidBodyMotion(...).
            r = obj.Space.pgaRigidBodyMotion(varargin{:});
        end

        function r = screwMotion3d(obj, varargin)
            %SCREWMOTION3D Space.screwMotion3d(...).
            r = obj.Space.screwMotion3d(varargin{:});
        end

        function r = pgaLineReflection3d(obj, varargin)
            %PGALINEREFLECTION3D Space.pgaLineReflection3d(...).
            r = obj.Space.pgaLineReflection3d(varargin{:});
        end

        % --- versors with renamed / overloaded entry points ---------------------------------------
        function s = scaling(obj, scale)
            %SCALING Space.scaling(scale) about the origin.
            s = obj.Space.scaling(scale);
        end

        function s = scalingAbout(obj, center, scale)
            %SCALINGABOUT Space.scaling(center, scale).
            s = obj.Space.scaling(center, scale);
        end

        function s = rotation(obj, u, v, angle)
            %ROTATION Space.euclideanRotationFromPlaneAngle(u, v, angle).
            s = obj.Space.euclideanRotationFromPlaneAngle(u, v, angle);
        end

        function s = rotationInPlane(obj, plane, angle)
            %ROTATIONINPLANE Space.euclideanRotationFromPlaneAngle(plane, angle).
            s = obj.Space.euclideanRotationFromPlaneAngle(plane, angle);
        end

        function s = rotationFromMatrix(obj, rotation)
            %ROTATIONFROMMATRIX Space.euclideanRotation(rotation).
            s = obj.Space.euclideanRotation(rotation);
        end

        function s = loxodromic(obj, source, sink, factor)
            %LOXODROMIC Space.loxodromicTransformation(source, sink, factor).
            s = obj.Space.loxodromicTransformation(source, sink, factor);
        end

        function s = loxodromicScaleShift(obj, direction, distance, scale)
            %LOXODROMICSCALESHIFT Space.loxodromicTransformation(direction, distance, scale).
            s = obj.Space.loxodromicTransformation(direction, distance, scale);
        end

        function s = circularRotation(obj, center, radius, normal, angle)
            %CIRCULARROTATION Space.circularRotation(center, radius, normal, angle).
            s = obj.Space.circularRotation(center, radius, normal, angle);
        end

        function s = circularRotationFromPlane(obj, sphereCenter, sphereSquaredRadius, planeBlade, planeDistance, angle)
            %CIRCULARROTATIONFROMPLANE Space.circularRotation(sphereCenter, sphereSquaredRadius, planeBlade, planeDistance, angle).
            s = obj.Space.circularRotation(sphereCenter, sphereSquaredRadius, planeBlade, planeDistance, angle);
        end

        function s = embedEuclideanSimilitude(obj, similitude)
            %EMBEDEUCLIDEANSIMILITUDE Space.euclideanSimilitude(similitude).
            s = obj.Space.euclideanSimilitude(similitude);
        end

        function s = rotation2d(obj, angle)
            %ROTATION2D Space.euclideanRotation2d(angle).
            s = obj.Space.euclideanRotation2d(angle);
        end

        function s = rotationAroundPoint2d(obj, point, angle)
            %ROTATIONAROUNDPOINT2D Space.euclideanRotationAroundPoint2d(point, angle).
            s = obj.Space.euclideanRotationAroundPoint2d(point, angle);
        end

        function s = rotation3d(obj, axis, angle)
            %ROTATION3D Space.euclideanRotation3d(axis, angle).
            s = obj.Space.euclideanRotation3d(axis, angle);
        end

        function s = rotationAroundAxis3d(obj, point, axis, angle)
            %ROTATIONAROUNDAXIS3D Space.euclideanRotationAroundAxis3d(point, axis, angle).
            s = obj.Space.euclideanRotationAroundAxis3d(point, axis, angle);
        end

        % --- versor algebra -------------------------------------------------------------------------
        function r = compose(obj, outer, inner) %#ok<INUSL>
            %COMPOSE outer.compose(inner).
            r = outer.compose(inner);
        end

        function r = inverse(obj, versor) %#ok<INUSL>
            %INVERSE versor.getInverse().
            r = versor.getInverse();
        end

        function k = reflectionCount(obj, versor) %#ok<INUSL>
            %REFLECTIONCOUNT versor.Count.
            k = versor.Count;
        end

        function s = scalingFactor(obj, versor) %#ok<INUSL>
            %SCALINGFACTOR versor.ScalingFactor.
            s = versor.ScalingFactor;
        end

        function y = mapVector(obj, versor, x) %#ok<INUSL>
            %MAPVECTOR versor.mapVector(x).
            y = versor.mapVector(x);
        end

        function r = mapSubspace(obj, versor, blade) %#ok<INUSL>
            %MAPSUBSPACE versor.mapSubspace(blade).
            r = versor.mapSubspace(blade);
        end

        function s = innerProduct(obj, a, b)
            %INNERPRODUCT Space.MinkowskiSpaceBase.innerProduct(a, b).
            s = obj.Space.MinkowskiSpaceBase.innerProduct(a, b);
        end
    end

    methods (Static, Hidden)
        function d = decoded(components)
            %DECODED Python _decoded: struct (Kind, Attitude, Center, SquaredRadius) of blade components.
            d = struct('Kind', components.Kind, 'Attitude', components.getVgaAttitude(), ...
                'Center', components.Center, 'SquaredRadius', components.SquaredRadius);
        end

        function p = pointCells(points)
            %POINTCELLS Points as a cell array of columns (from an n x k matrix or a cell array).
            if iscell(points)
                p = points;
            else
                p = num2cell(points, 1);
            end
        end
    end
end
