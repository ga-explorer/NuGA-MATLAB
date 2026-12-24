classdef CGaGeometricSpaceValidations < handle
    %CGAGEOMETRICSPACEVALIDATIONS FluentAssertions checks on a CGA geometric space.
    %   Port of validations/cga_geometric_space_validations.py (C#
    %   Validations/Geometry/CGaGeometricSpaceValidations.cs): Hodge and GA duals, encode/decode
    %   of every blade kind (OPNS and IPNS), blade conversions, supporting simplices and the
    %   versors (translation, scaling, rotation, reflections, spherical inversion, transversion).
    %   validateAll runs every check for Euclidean dimensions 2..15 as in C# and stops at the
    %   first failure; run runs each check separately and collects the failures.
    %
    %   v = nuga.validations.CGaGeometricSpaceValidations();              % canonical space, seed 10
    %   v = nuga.validations.CGaGeometricSpaceValidations('nuga.geometry.WittCGaGeometricSpace');
    %   failures = v.run(2, 4);           % struct array (N, Check, Error), one entry per failure
    %   bad = nuga.validations.CGaGeometricSpaceValidations.runCgaGeometricSpaceValidations(2, 4);
    %
    %   Porting notes
    %   - The space class is given by its class name (Python passes the class object).
    %   - Iterations (Python class attribute iterations = 10) is a public property so that an
    %     instance can override it, as a Python instance attribute can.
    %   - CHECKS holds the MATLAB method names (lowerCamelCase of the Python names).
    %   - Random subspaces draw from RandomGenerator.Generator (the RandStream of the
    %     nuga.validations.CgaRandom); Python passes the CgaRandom, which forwards to NumPy.
    %   - Point lists are cell arrays of column vectors, splatted into the *FromPoints and
    %     *RealRound encoders (Python *points).
    %   - checkApprox forwards to nuga.validations.CgaCommon.checkApprox; when the Hidden
    %     ApproxObserver is a function handle it is first called as f(actual, expected, tolerance)
    %     (MATLAB-only test hook; the Python reference generator patches check_approx instead).

    properties (SetAccess = protected)
        SpaceClass          % class name of the CGA space (default 'nuga.geometry.CanonicalCGaGeometricSpace')
        RandomGenerator     % nuga.validations.CgaRandom(seed)
        GeometricSpace = [] % the space built by initSpaces ([] before the first call)
    end

    properties
        Iterations = 10     % repetitions of every check (Python iterations)
    end

    properties (Hidden)
        ApproxObserver = [] % [] or @(actual, expected, tolerance), called by checkApprox (test hook)
    end

    properties (Dependent)
        VSpaceDimensions    % Euclidean dimension n of GeometricSpace
        MinkowskiSpaceBase  % GeometricSpace.MinkowskiSpaceBase
        EuclideanSpaceBase  % GeometricSpace.EuclideanSpaceBase
        Tolerances          % GeometricSpace.Tolerances
    end

    properties (Constant)
        % The checks in the C# order (method names).
        CHECKS = {'validateHodgeDuals', 'validateEuclideanNormals', 'validateEmbedEuclideanSubspace', ...
            'validateOpnsIpnsBladeKinds', 'validateIpnsPoints', 'validateIpnsSpheres', ...
            'validateOpnsIpnsBladeDuality', 'validateOpnsIpnsDecoding', 'validateOpnsIpnsComponentsDecoding', ...
            'validateOpnsIpnsHyperSphereComponentsDecoding', 'validateSupportingSimplex', ...
            'validateOpnsIpnsBladeConversion', 'validateTranslationVersor', 'validateScalingVersor', ...
            'validateRotationVersor', 'validateHyperPlaneReflectionVersor', 'validatePointReflectionVersor', ...
            'validateSphericalInversionVersor', 'validateTransversionVersor', 'validateFactorOutVector'}
    end

    properties (Constant, Hidden)
        CanonicalClass = 'nuga.geometry.CanonicalCGaGeometricSpace'
        WittClass = 'nuga.geometry.WittCGaGeometricSpace'
    end

    % =====================================================================
    methods
        function obj = CGaGeometricSpaceValidations(spaceClass, seed)
            %CGAGEOMETRICSPACEVALIDATIONS CGaGeometricSpaceValidations(spaceClass = canonical, seed = 10).
            if nargin < 1 || isempty(spaceClass)
                spaceClass = nuga.validations.CGaGeometricSpaceValidations.CanonicalClass;
            end
            if nargin < 2 || isempty(seed)
                seed = 10;
            end
            obj.SpaceClass = char(spaceClass);
            obj.RandomGenerator = nuga.validations.CgaRandom(seed);
        end

        function n = get.VSpaceDimensions(obj)
            n = obj.GeometricSpace.EuclideanSpaceBase.Dimensions;
        end

        function s = get.MinkowskiSpaceBase(obj)
            s = obj.GeometricSpace.MinkowskiSpaceBase;
        end

        function s = get.EuclideanSpaceBase(obj)
            s = obj.GeometricSpace.EuclideanSpaceBase;
        end

        function t = get.Tolerances(obj)
            t = obj.GeometricSpace.Tolerances;
        end

        function initSpaces(obj, n, verbose)
            %INITSPACES Build the CGA space of Euclidean dimension n (zero tolerance 1e-9).
            %   initSpaces(n, verbose = false) prints "Validating <n> dimensions" when verbose.
            if nargin < 3 || isempty(verbose)
                verbose = false;
            end
            if verbose
                fprintf('Validating %d dimensions\n', n);
            end
            tolerances = nuga.NumericalLinearAlgebraTolerances.fromDimensions(n, 1e-9);
            if strcmp(obj.SpaceClass, nuga.validations.CGaGeometricSpaceValidations.WittClass)
                minkowskiSpace = nuga.WittQuadraticSpace.minkowski(n + 2, tolerances);
            else
                minkowskiSpace = nuga.CanonicalQuadraticSpace.minkowski(n + 2, tolerances);
            end
            euclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(n, tolerances);
            obj.GeometricSpace = feval([obj.SpaceClass '.create'], minkowskiSpace, euclideanSpace);
        end

        % ------------------------------------------------------------------ duals
        function validateHodgeDuals(obj)
            %VALIDATEHODGEDUALS undual(dual(A)) = A and **A = (-1)^(k(n-k)) A.
            n = obj.VSpaceDimensions;
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 0:obj.VSpaceDimensions
                    attitude1 = obj.randomEuclideanSubspace(k, -5, 5);
                    normal1 = attitude1.gaDual();
                    attitude2 = normal1.gaUndual();
                    scale = attitude2.getRelativeScale(attitude1);
                    obj.checkApprox(scale, 1, obj.Tolerances.Equivalence);
                    doubleHodgeScale = (-1)^(k * (n - k));
                    obj.checkApprox(attitude1.hodgeDual().hodgeDual().getRelativeScale(attitude1), doubleHodgeScale, 1e-12);
                end
            end
        end

        function validateEuclideanNormals(obj)
            %VALIDATEEUCLIDEANNORMALS undual(dual(A)) = A and dual(dual(A)) = (-1)^(n(n-1)/2) A.
            n = obj.VSpaceDimensions;
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 0:obj.VSpaceDimensions
                    attitude1 = obj.randomEuclideanSubspace(k, -5, 5);
                    normal1 = attitude1.gaDual();
                    attitude2 = normal1.gaUndual();
                    scale = attitude2.getRelativeScale(attitude1);
                    obj.checkApprox(scale, 1, obj.Tolerances.Equivalence);
                    doubleGaDualScale = (-1)^(n * (n - 1) / 2);
                    obj.checkApprox(attitude1.gaDual().gaDual().getRelativeScale(attitude1), doubleGaDualScale, 1e-12);
                end
            end
        end

        % ------------------------------------------------------------------ IPNS points and spheres
        function validateIpnsPoints(obj)
            %VALIDATEIPNSPOINTS Weighted points decode to their weight, centre and full attitude.
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                vgaP = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                w = rg.getFloat64(-3, 3);
                cgaP = gs.point(vgaP, w);
                components = gs.decodeIpnsTangent(cgaP);
                obj.checkApprox(cgaP.magnitude(), 0, obj.Tolerances.Geometric);
                obj.check(gs.isIpnsPointOrHyperSphere(cgaP));
                w = abs(w);
                weight = gs.decodeIpnsTangentWeight(cgaP);
                obj.checkApprox(weight, w, obj.Tolerances.Equivalence);
                obj.checkApprox((components.getWeight() - w), 0, obj.Tolerances.Equivalence);
                center = gs.decodeIpnsTangentCenter(cgaP);
                obj.checkApprox(nuga.validations.CgaCommon.l2((center - vgaP)), 0, obj.Tolerances.Equivalence);
                obj.checkApprox(nuga.validations.CgaCommon.l2((components.Center - vgaP)), 0, obj.Tolerances.Equivalence);
                attitude = gs.decodeIpnsTangentVgaAttitude(cgaP);
                obj.checkEqual(attitude.SubspaceDimensions, obj.VSpaceDimensions);
                obj.checkEqual(components.getVgaAttitude().SubspaceDimensions, obj.VSpaceDimensions);
            end
        end

        function validateIpnsSpheres(obj)
            %VALIDATEIPNSSPHERES IPNS hyperspheres decode to their weight, squared radius, centre and attitude.
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                vgaP = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                w = rg.getFloat64(-3, 3);
                radius2 = rg.getFloat64(-10, 10);
                cgaP = gs.ipnsHyperSphere(vgaP, radius2, w);
                components = gs.decodeIpnsRound(cgaP);
                obj.check(gs.isIpnsPointOrHyperSphere(cgaP));
                w = abs(w);
                weight = gs.decodeIpnsRoundWeight(cgaP);
                obj.checkApprox(weight, w, obj.Tolerances.Equivalence);
                obj.checkApprox((components.getWeight() - w), 0, obj.Tolerances.Equivalence);
                squaredRadius = gs.decodeIpnsRoundSquaredRadius(cgaP);
                obj.checkApprox(squaredRadius, radius2, obj.Tolerances.Equivalence);
                obj.checkApprox(components.SquaredRadius, radius2, obj.Tolerances.Equivalence);
                center = gs.decodeIpnsRoundCenter(cgaP);
                obj.checkApprox(nuga.validations.CgaCommon.l2((center - vgaP)), 0, obj.Tolerances.Equivalence);
                obj.checkApprox(nuga.validations.CgaCommon.l2((components.Center - vgaP)), 0, obj.Tolerances.Equivalence);
                attitude = gs.decodeIpnsRoundVgaAttitude(cgaP);
                obj.checkEqual(attitude.SubspaceDimensions, obj.VSpaceDimensions);
                obj.checkEqual(components.getVgaAttitude().SubspaceDimensions, obj.VSpaceDimensions);
            end
        end

        function validateEmbedEuclideanSubspace(obj)
            %VALIDATEEMBEDEUCLIDEANSUBSPACE An embedded Euclidean blade has the same GA text.
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 1:obj.VSpaceDimensions - 1
                    vgaE = obj.randomEuclideanSubspace(k, -5, 5);
                    cgaE = obj.GeometricSpace.euclideanSubspace(vgaE);
                    obj.checkEqual(vgaE.toGaText(), cgaE.toGaText());
                end
            end
        end

        % ------------------------------------------------------------------ blade kinds and duality
        function validateOpnsIpnsBladeDuality(obj)
            %VALIDATEOPNSIPNSBLADEDUALITY dual(OPNS X) is the IPNS X and undual(IPNS X) the OPNS X.
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 0:obj.VSpaceDimensions
                    center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                    weight = rg.getFloat64(-3, 3);
                    radiusSquared = rg.getFloat64(-10, 10);
                    attitude = obj.randomEuclideanSubspace(k, 0.1, 10.1);
                    opnsDirection = gs.opnsDirection(attitude, weight);
                    opnsTangent = gs.opnsTangent(center, attitude, weight);
                    opnsFlat = gs.opnsFlat(center, attitude, weight);
                    opnsRound = gs.opnsRound(center, attitude, radiusSquared, weight);
                    ipnsDirection = gs.ipnsDirection(attitude, weight);
                    ipnsTangent = gs.ipnsTangent(center, attitude, weight);
                    ipnsFlat = gs.ipnsFlat(center, attitude, weight);
                    ipnsRound = gs.ipnsRound(center, attitude, radiusSquared, weight);
                    obj.check(opnsDirection.gaDual().isSameSubspace(ipnsDirection));
                    obj.check(ipnsDirection.gaUndual().isSameSubspace(opnsDirection));
                    obj.check(opnsTangent.gaDual().isSameSubspace(ipnsTangent));
                    obj.check(ipnsTangent.gaUndual().isSameSubspace(opnsTangent));
                    obj.check(opnsFlat.gaDual().isSameSubspace(ipnsFlat));
                    obj.check(ipnsFlat.gaUndual().isSameSubspace(opnsFlat));
                    obj.check(opnsRound.gaDual().isSameSubspace(ipnsRound));
                    obj.check(ipnsRound.gaUndual().isSameSubspace(opnsRound));
                end
            end
        end

        function validateOpnsIpnsBladeKinds(obj)
            %VALIDATEOPNSIPNSBLADEKINDS Every encoder output is classified as its own kind (OPNS and IPNS).
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            n = obj.VSpaceDimensions;
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 0:n
                    center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                    radiusSquared = rg.getFloat64(-10, 10);
                    attitude = obj.randomEuclideanSubspace(k, 0.1, 10.1);
                    weight = attitude.magnitude();
                    opnsDirection = gs.opnsDirection(attitude, weight);
                    ipnsDirection = gs.ipnsDirection(attitude, weight);
                    opnsFlat = gs.opnsFlat(center, attitude, weight);
                    ipnsFlat = gs.ipnsFlat(center, attitude, weight);
                    opnsTangent = gs.opnsTangent(center, attitude, weight);
                    ipnsTangent = gs.ipnsTangent(center, attitude, weight);
                    opnsRound = gs.opnsRound(center, attitude, radiusSquared, weight);
                    ipnsRound = gs.ipnsRound(center, attitude, radiusSquared, weight);
                    obj.check(gs.isOpnsDirection(opnsDirection));
                    obj.check(gs.isIpnsDirection(ipnsDirection));
                    obj.check(gs.isDirection(opnsDirection));
                    obj.check(gs.isDirection(ipnsDirection));
                    obj.checkEqual(gs.getOpnsBladeKind(opnsDirection), nuga.geometry.CGaBladeKind.DIRECTION);
                    obj.checkEqual(gs.getIpnsBladeKind(ipnsDirection), nuga.geometry.CGaBladeKind.DIRECTION);
                    obj.checkEqual(gs.getBladeKind(opnsDirection), nuga.geometry.CGaBladeKind.DIRECTION);
                    obj.checkEqual(gs.getBladeKind(ipnsDirection), nuga.geometry.CGaBladeKind.DIRECTION);
                    obj.check(gs.isOpnsFlat(opnsFlat));
                    obj.check(gs.isIpnsFlat(ipnsFlat));
                    obj.check(gs.isFlat(opnsFlat));
                    obj.check(gs.isFlat(ipnsFlat));
                    obj.checkEqual(gs.getOpnsBladeKind(opnsFlat), nuga.geometry.CGaBladeKind.FLAT);
                    obj.checkEqual(gs.getIpnsBladeKind(ipnsFlat), nuga.geometry.CGaBladeKind.FLAT);
                    obj.checkEqual(gs.getBladeKind(opnsFlat), nuga.geometry.CGaBladeKind.FLAT);
                    obj.checkEqual(gs.getBladeKind(ipnsFlat), nuga.geometry.CGaBladeKind.FLAT);
                    obj.check(gs.isOpnsTangent(opnsTangent));
                    obj.check(gs.isIpnsTangent(ipnsTangent));
                    obj.check(gs.isTangent(opnsTangent));
                    obj.check(gs.isTangent(ipnsTangent));
                    obj.checkEqual(gs.getOpnsBladeKind(opnsTangent), nuga.geometry.CGaBladeKind.TANGENT);
                    obj.checkEqual(gs.getIpnsBladeKind(ipnsTangent), nuga.geometry.CGaBladeKind.TANGENT);
                    obj.checkEqual(gs.getBladeKind(opnsTangent), nuga.geometry.CGaBladeKind.TANGENT);
                    obj.checkEqual(gs.getBladeKind(ipnsTangent), nuga.geometry.CGaBladeKind.TANGENT);
                    obj.check(gs.isOpnsRound(opnsRound));
                    obj.check(gs.isIpnsRound(ipnsRound));
                    obj.check(gs.isRound(opnsRound));
                    obj.check(gs.isRound(ipnsRound));
                    obj.checkEqual(gs.getOpnsBladeKind(opnsRound), nuga.geometry.CGaBladeKind.ROUND);
                    obj.checkEqual(gs.getIpnsBladeKind(ipnsRound), nuga.geometry.CGaBladeKind.ROUND);
                    obj.checkEqual(gs.getBladeKind(opnsRound), nuga.geometry.CGaBladeKind.ROUND);
                    obj.checkEqual(gs.getBladeKind(ipnsRound), nuga.geometry.CGaBladeKind.ROUND);
                    if ~gs.isOpnsRound(opnsRound)
                        % unreachable (the check above already failed); kept as in Python
                        ei = gs.ei();
                        fprintf('%s\n', nuga.PlaneExponential.pyFloatRepr(opnsRound.magnitudeSquared()));
                        fprintf('%s\n', ei.gaOp(opnsRound).toCgaEpnText());
                        fprintf('%s\n', ei.gaLcp(opnsRound).toCgaEpnText());
                        obj.check(false);
                    end
                end
            end
        end

        function validateOpnsIpnsDecoding(obj)
            %VALIDATEOPNSIPNSDECODING OPNS and IPNS encodings of the same object decode to the same components.
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 0:obj.VSpaceDimensions
                    center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                    weight = rg.getFloat64(-3, 3);
                    radiusSquared = rg.getFloat64(-10, 10);
                    attitude = obj.randomEuclideanSubspace(k, 0.1, 10.1);
                    attitudeMagnitude = attitude.magnitude();
                    attitude = attitude.divide(attitudeMagnitude);
                    weight = weight * attitudeMagnitude;
                    opnsDirection = gs.opnsDirection(attitude, weight);
                    ipnsDirection = gs.ipnsDirection(attitude, weight);
                    opnsFlat = gs.opnsFlat(center, attitude, weight);
                    ipnsFlat = gs.ipnsFlat(center, attitude, weight);
                    opnsTangent = gs.opnsTangent(center, attitude, weight);
                    ipnsTangent = gs.ipnsTangent(center, attitude, weight);
                    opnsRound = gs.opnsRound(center, attitude, radiusSquared, weight);
                    ipnsRound = gs.ipnsRound(center, attitude, radiusSquared, weight);
                    opnsDirectionComponents = gs.decodeOpnsDirection(opnsDirection);
                    ipnsDirectionComponents = gs.decodeIpnsDirection(ipnsDirection);
                    opnsFlatComponents = gs.decodeOpnsFlat(opnsFlat);
                    ipnsFlatComponents = gs.decodeIpnsFlat(ipnsFlat);
                    opnsRoundComponents = gs.decodeOpnsRound(opnsRound);
                    ipnsRoundComponents = gs.decodeIpnsRound(ipnsRound);
                    opnsTangentComponents = gs.decodeOpnsTangent(opnsTangent);
                    ipnsTangentComponents = gs.decodeIpnsTangent(ipnsTangent);
                    obj.check(opnsDirectionComponents.isSameAs(ipnsDirectionComponents, 1e-9));
                    obj.check(opnsFlatComponents.isSameAs(ipnsFlatComponents, 1e-9));
                    obj.check(opnsTangentComponents.isSameAs(ipnsTangentComponents, 1e-9));
                    obj.check(opnsRoundComponents.isSameAs(ipnsRoundComponents, 1e-9));
                    obj.check(gs.isDirection(opnsDirection));
                    obj.check(gs.isFlat(opnsFlat));
                    obj.check(gs.isTangent(opnsTangent));
                    obj.check(gs.isRound(opnsRound));
                    obj.check(gs.isDirection(ipnsDirection));
                    obj.check(gs.isFlat(ipnsFlat));
                    obj.check(gs.isTangent(ipnsTangent));
                    obj.check(gs.isRound(ipnsRound));
                    obj.check(gs.isOpnsDirection(opnsDirection));
                    obj.check(gs.isOpnsFlat(opnsFlat));
                    obj.check(gs.isOpnsTangent(opnsTangent));
                    obj.check(gs.isOpnsRound(opnsRound));
                    obj.check(gs.isIpnsDirection(ipnsDirection));
                    obj.check(gs.isIpnsFlat(ipnsFlat));
                    obj.check(gs.isIpnsTangent(ipnsTangent));
                    obj.check(gs.isIpnsRound(ipnsRound));
                end
            end
        end

        function validateOpnsIpnsComponentsDecoding(obj)
            %VALIDATEOPNSIPNSCOMPONENTSDECODING Every component decoder returns the encoded attitude, normal, weight, centre and radius.
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            nearEq = @nuga.validations.CgaCommon.isNearEqual;
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 0:obj.VSpaceDimensions
                    center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                    radiusSquared = rg.getFloat64(-10, 10);
                    vgaAttitude = obj.randomEuclideanSubspace(k, -5, 5);
                    cgaAttitude = gs.euclideanSubspace(vgaAttitude);
                    vgaNormal = vgaAttitude.gaDual();
                    cgaNormal = gs.euclideanSubspace(vgaNormal);
                    weight = vgaAttitude.magnitude();
                    opnsDirection = gs.opnsDirection(vgaAttitude);
                    ipnsDirection = gs.ipnsDirection(vgaAttitude);
                    opnsFlat = gs.opnsFlat(center, vgaAttitude);
                    ipnsFlat = gs.ipnsFlat(center, vgaAttitude);
                    opnsTangent = gs.opnsTangent(center, vgaAttitude);
                    ipnsTangent = gs.ipnsTangent(center, vgaAttitude);
                    opnsRound = gs.opnsRound(center, vgaAttitude, radiusSquared);
                    ipnsRound = gs.ipnsRound(center, vgaAttitude, radiusSquared);
                    opnsDirectionComponents = gs.decodeOpnsDirection(opnsDirection);
                    ipnsDirectionComponents = gs.decodeIpnsDirection(ipnsDirection);
                    opnsFlatComponents = gs.decodeOpnsFlat(opnsFlat);
                    ipnsFlatComponents = gs.decodeIpnsFlat(ipnsFlat);
                    opnsTangentComponents = gs.decodeOpnsTangent(opnsTangent);
                    ipnsTangentComponents = gs.decodeIpnsTangent(ipnsTangent);
                    opnsRoundComponents = gs.decodeOpnsRound(opnsRound);
                    ipnsRoundComponents = gs.decodeIpnsRound(ipnsRound);
                    obj.check(opnsDirectionComponents.isSameAs(ipnsDirectionComponents, 1e-9));
                    obj.check(opnsFlatComponents.isSameAs(ipnsFlatComponents, 1e-9));
                    obj.check(opnsTangentComponents.isSameAs(ipnsTangentComponents, 1e-9));
                    obj.check(opnsRoundComponents.isSameAs(ipnsRoundComponents, 1e-9));
                    obj.check(opnsDirectionComponents.getVgaAttitude().isSameSubspace(vgaAttitude));
                    obj.check(ipnsDirectionComponents.getVgaAttitude().isSameSubspace(vgaAttitude));
                    obj.check(opnsDirectionComponents.getVgaNormal().isSameSubspace(vgaNormal));
                    obj.check(ipnsDirectionComponents.getVgaNormal().isSameSubspace(vgaNormal));
                    obj.check(opnsDirectionComponents.getCgaAttitude().isSameSubspace(cgaAttitude));
                    obj.check(ipnsDirectionComponents.getCgaAttitude().isSameSubspace(cgaAttitude));
                    obj.check(opnsDirectionComponents.getCgaNormal().isSameSubspace(cgaNormal));
                    obj.check(ipnsDirectionComponents.getCgaNormal().isSameSubspace(cgaNormal));
                    obj.check(gs.decodeOpnsDirectionVgaAttitude(opnsDirection).isSameSubspace(vgaAttitude));
                    obj.check(gs.decodeIpnsDirectionVgaAttitude(ipnsDirection).isSameSubspace(vgaAttitude));
                    obj.check(gs.decodeOpnsDirectionVgaNormal(opnsDirection).isSameSubspace(vgaNormal));
                    obj.check(gs.decodeIpnsDirectionVgaNormal(ipnsDirection).isSameSubspace(vgaNormal));
                    obj.check(gs.decodeOpnsDirectionCgaAttitude(opnsDirection).isSameSubspace(cgaAttitude));
                    obj.check(gs.decodeIpnsDirectionCgaAttitude(ipnsDirection).isSameSubspace(cgaAttitude));
                    obj.check(gs.decodeOpnsDirectionCgaNormal(opnsDirection).isSameSubspace(cgaNormal));
                    obj.check(gs.decodeIpnsDirectionCgaNormal(ipnsDirection).isSameSubspace(cgaNormal));
                    obj.check(opnsFlatComponents.getVgaAttitude().isSameSubspace(vgaAttitude));
                    obj.check(ipnsFlatComponents.getVgaAttitude().isSameSubspace(vgaAttitude));
                    obj.check(opnsFlatComponents.getVgaNormal().isSameSubspace(vgaNormal));
                    obj.check(ipnsFlatComponents.getVgaNormal().isSameSubspace(vgaNormal));
                    obj.check(opnsFlatComponents.getCgaAttitude().isSameSubspace(cgaAttitude));
                    obj.check(ipnsFlatComponents.getCgaAttitude().isSameSubspace(cgaAttitude));
                    obj.check(opnsFlatComponents.getCgaNormal().isSameSubspace(cgaNormal));
                    obj.check(ipnsFlatComponents.getCgaNormal().isSameSubspace(cgaNormal));
                    obj.check(gs.decodeOpnsFlatVgaAttitude(opnsFlat).isSameSubspace(vgaAttitude));
                    obj.check(gs.decodeIpnsFlatVgaAttitude(ipnsFlat).isSameSubspace(vgaAttitude));
                    obj.check(gs.decodeOpnsFlatVgaNormal(opnsFlat).isSameSubspace(vgaNormal));
                    obj.check(gs.decodeIpnsFlatVgaNormal(ipnsFlat).isSameSubspace(vgaNormal));
                    obj.check(gs.decodeOpnsFlatCgaAttitude(opnsFlat).isSameSubspace(cgaAttitude));
                    obj.check(gs.decodeIpnsFlatCgaAttitude(ipnsFlat).isSameSubspace(cgaAttitude));
                    obj.check(gs.decodeOpnsFlatCgaNormal(opnsFlat).isSameSubspace(cgaNormal));
                    obj.check(gs.decodeIpnsFlatCgaNormal(ipnsFlat).isSameSubspace(cgaNormal));
                    obj.check(opnsTangentComponents.getVgaAttitude().isSameSubspace(vgaAttitude));
                    obj.check(ipnsTangentComponents.getVgaAttitude().isSameSubspace(vgaAttitude));
                    obj.check(opnsTangentComponents.getVgaNormal().isSameSubspace(vgaNormal));
                    obj.check(ipnsTangentComponents.getVgaNormal().isSameSubspace(vgaNormal));
                    obj.check(opnsTangentComponents.getCgaAttitude().isSameSubspace(cgaAttitude));
                    obj.check(ipnsTangentComponents.getCgaAttitude().isSameSubspace(cgaAttitude));
                    obj.check(opnsTangentComponents.getCgaNormal().isSameSubspace(cgaNormal));
                    obj.check(ipnsTangentComponents.getCgaNormal().isSameSubspace(cgaNormal));
                    obj.check(gs.decodeOpnsTangentVgaAttitude(opnsTangent).isSameSubspace(vgaAttitude));
                    obj.check(gs.decodeIpnsTangentVgaAttitude(ipnsTangent).isSameSubspace(vgaAttitude));
                    obj.check(gs.decodeOpnsTangentVgaNormal(opnsTangent).isSameSubspace(vgaNormal));
                    obj.check(gs.decodeIpnsTangentVgaNormal(ipnsTangent).isSameSubspace(vgaNormal));
                    obj.check(gs.decodeOpnsTangentCgaAttitude(opnsTangent).isSameSubspace(cgaAttitude));
                    obj.check(gs.decodeIpnsTangentCgaAttitude(ipnsTangent).isSameSubspace(cgaAttitude));
                    obj.check(gs.decodeOpnsTangentCgaNormal(opnsTangent).isSameSubspace(cgaNormal));
                    obj.check(gs.decodeIpnsTangentCgaNormal(ipnsTangent).isSameSubspace(cgaNormal));
                    obj.check(opnsRoundComponents.getVgaAttitude().isSameSubspace(vgaAttitude));
                    obj.check(ipnsRoundComponents.getVgaAttitude().isSameSubspace(vgaAttitude));
                    obj.check(opnsRoundComponents.getVgaNormal().isSameSubspace(vgaNormal));
                    obj.check(ipnsRoundComponents.getVgaNormal().isSameSubspace(vgaNormal));
                    obj.check(opnsRoundComponents.getCgaAttitude().isSameSubspace(cgaAttitude));
                    obj.check(ipnsRoundComponents.getCgaAttitude().isSameSubspace(cgaAttitude));
                    obj.check(opnsRoundComponents.getCgaNormal().isSameSubspace(cgaNormal));
                    obj.check(ipnsRoundComponents.getCgaNormal().isSameSubspace(cgaNormal));
                    obj.check(gs.decodeOpnsRoundVgaAttitude(opnsRound).isSameSubspace(vgaAttitude));
                    obj.check(gs.decodeIpnsRoundVgaAttitude(ipnsRound).isSameSubspace(vgaAttitude));
                    obj.check(gs.decodeOpnsRoundVgaNormal(opnsRound).isSameSubspace(vgaNormal));
                    obj.check(gs.decodeIpnsRoundVgaNormal(ipnsRound).isSameSubspace(vgaNormal));
                    obj.check(gs.decodeOpnsRoundCgaAttitude(opnsRound).isSameSubspace(cgaAttitude));
                    obj.check(gs.decodeIpnsRoundCgaAttitude(ipnsRound).isSameSubspace(cgaAttitude));
                    obj.check(gs.decodeOpnsRoundCgaNormal(opnsRound).isSameSubspace(cgaNormal));
                    obj.check(gs.decodeIpnsRoundCgaNormal(ipnsRound).isSameSubspace(cgaNormal));
                    obj.check(nearEq(gs.decodeOpnsDirectionWeight(opnsDirection), weight));
                    obj.check(nearEq(gs.decodeIpnsDirectionWeight(ipnsDirection), weight));
                    obj.check(nearEq(gs.decodeOpnsFlatWeight(opnsFlat), weight));
                    obj.check(nearEq(gs.decodeIpnsFlatWeight(ipnsFlat), weight));
                    obj.check(nearEq(gs.decodeOpnsTangentWeight(opnsTangent), weight));
                    obj.check(nearEq(gs.decodeIpnsTangentWeight(ipnsTangent), weight));
                    obj.check(nearEq(gs.decodeOpnsRoundWeight(opnsRound), weight));
                    obj.check(nearEq(gs.decodeIpnsRoundWeight(ipnsRound), weight));
                    obj.check(gs.opnsFlatContainsPoint(opnsFlat, gs.decodeOpnsFlatCenter(opnsFlat)));
                    obj.check(gs.ipnsFlatContainsPoint(ipnsFlat, gs.decodeIpnsFlatCenter(ipnsFlat)));
                    obj.checkApprox(gs.opnsFlatDistanceToPoint(opnsFlat, center), 0, 1e-10);
                    obj.checkApprox(gs.ipnsFlatDistanceToPoint(ipnsFlat, center), 0, 1e-10);
                    obj.check(nearEq(gs.decodeOpnsTangentCenter(opnsTangent), center, 1e-10));
                    obj.check(nearEq(gs.decodeIpnsTangentCenter(ipnsTangent), center, 1e-10));
                    obj.check(nearEq(gs.decodeOpnsRoundCenter(opnsRound), center, 1e-10));
                    obj.check(nearEq(gs.decodeIpnsRoundCenter(ipnsRound), center, 1e-10));
                    obj.check(nearEq(gs.decodeOpnsRoundCenterAndSquaredRadius(opnsRound).Center, center, 1e-10));
                    obj.check(nearEq(gs.decodeIpnsRoundCenterAndSquaredRadius(ipnsRound).Center, center, 1e-10));
                    obj.check(nearEq(gs.decodeOpnsRoundSquaredRadius(opnsRound), radiusSquared, 1e-10));
                    obj.check(nearEq(gs.decodeIpnsRoundSquaredRadius(ipnsRound), radiusSquared, 1e-10));
                    obj.check(nearEq(gs.decodeOpnsRoundCenterAndSquaredRadius(opnsRound).SquaredRadius, radiusSquared, 1e-10));
                    obj.check(nearEq(gs.decodeIpnsRoundCenterAndSquaredRadius(ipnsRound).SquaredRadius, radiusSquared, 1e-10));
                end
            end
        end

        function validateOpnsIpnsHyperSphereComponentsDecoding(obj)
            %VALIDATEOPNSIPNSHYPERSPHERECOMPONENTSDECODING The hypersphere decoders return the encoded components.
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            nearEq = @nuga.validations.CgaCommon.isNearEqual;
            n = obj.VSpaceDimensions;
            for i = 1:obj.Iterations %#ok<FXUP>
                center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                radiusSquared = rg.getFloat64(-10, 10);
                vgaAttitude = obj.randomEuclideanSubspace(n, -5, 5);
                cgaAttitude = gs.euclideanSubspace(vgaAttitude);
                vgaNormal = vgaAttitude.gaDual();
                cgaNormal = gs.euclideanSubspace(vgaNormal);
                weight = vgaAttitude.magnitude();
                % C# passes vgaAttitude.Weight. That drops the orientation of the random basis and has
                % the wrong sign: ipnsHyperSphere(c, rho^2, w) decodes to the attitude -w*I (it equals
                % -ipnsRound(c, w*I, rho^2)). Passing -(oriented weight) makes the attitude checks meaningful.
                orientedWeight = vgaAttitude.Weight * nuga.validations.CgaCommon.det(vgaAttitude.BasisMatrix);
                ipnsRound = gs.ipnsHyperSphere(center, radiusSquared, -orientedWeight);
                opnsRound = ipnsRound.gaUndual();
                opnsRoundComponents = gs.decodeOpnsHyperSphere(opnsRound);
                ipnsRoundComponents = gs.decodeIpnsHyperSphere(ipnsRound);
                obj.check(opnsRoundComponents.isSameAs(ipnsRoundComponents, 1e-9));
                obj.check(gs.decodeOpnsHyperSphereVgaAttitude(opnsRound).isSameSubspace(vgaAttitude));
                obj.check(gs.decodeIpnsHyperSphereVgaAttitude(ipnsRound).isSameSubspace(vgaAttitude));
                obj.check(gs.decodeOpnsHyperSphereVgaNormal(opnsRound).isSameSubspace(vgaNormal));
                obj.check(gs.decodeIpnsHyperSphereVgaNormal(ipnsRound).isSameSubspace(vgaNormal));
                obj.check(gs.decodeOpnsHyperSphereCgaAttitude(opnsRound).isSameSubspace(cgaAttitude));
                obj.check(gs.decodeIpnsHyperSphereCgaAttitude(ipnsRound).isSameSubspace(cgaAttitude));
                obj.check(gs.decodeOpnsHyperSphereCgaNormal(opnsRound).isSameSubspace(cgaNormal));
                obj.check(gs.decodeIpnsHyperSphereCgaNormal(ipnsRound).isSameSubspace(cgaNormal));
                obj.check(nearEq(gs.decodeOpnsHyperSphereWeight(opnsRound), weight));
                obj.check(nearEq(gs.decodeIpnsHyperSphereWeight(ipnsRound), weight));
                obj.check(nearEq(gs.decodeOpnsHyperSphereCenter(opnsRound), center, 1e-10));
                obj.check(nearEq(gs.decodeIpnsHyperSphereCenter(ipnsRound), center, 1e-10));
                obj.check(nearEq(gs.decodeOpnsHyperSphereCenterAndSquaredRadius(opnsRound).Center, center, 1e-10));
                obj.check(nearEq(gs.decodeIpnsHyperSphereCenterAndSquaredRadius(ipnsRound).Center, center, 1e-10));
                obj.check(nearEq(gs.decodeOpnsHyperSphereSquaredRadius(opnsRound), radiusSquared, 1e-10));
                obj.check(nearEq(gs.decodeIpnsHyperSphereSquaredRadius(ipnsRound), radiusSquared, 1e-10));
                obj.check(nearEq(gs.decodeOpnsHyperSphereCenterAndSquaredRadius(opnsRound).SquaredRadius, radiusSquared, 1e-10));
                obj.check(nearEq(gs.decodeIpnsHyperSphereCenterAndSquaredRadius(ipnsRound).SquaredRadius, radiusSquared, 1e-10));
            end
        end

        function validateOpnsIpnsBladeConversion(obj)
            %VALIDATEOPNSIPNSBLADECONVERSION Component round trips and the 24 kind conversions.
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 1:obj.VSpaceDimensions
                    center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                    radiusSquared = rg.getFloat64(-10, 10);
                    vgaAttitude = obj.randomEuclideanSubspace(k, -5, 5);
                    opnsDirection = gs.opnsDirection(vgaAttitude);
                    ipnsDirection = gs.ipnsDirection(vgaAttitude);
                    opnsFlat = gs.opnsFlat(center, vgaAttitude);
                    ipnsFlat = gs.ipnsFlat(center, vgaAttitude);
                    opnsTangent = gs.opnsTangent(center, vgaAttitude);
                    ipnsTangent = gs.ipnsTangent(center, vgaAttitude);
                    opnsRound = gs.opnsRound(center, vgaAttitude, radiusSquared);
                    ipnsRound = gs.ipnsRound(center, vgaAttitude, radiusSquared);
                    obj.check(gs.decodeOpnsDirection(opnsDirection).getOpnsDirectionBlade().isSameSubspace(opnsDirection));
                    obj.check(gs.decodeOpnsDirection(opnsDirection).getIpnsDirectionBlade().isSameSubspace(ipnsDirection));
                    obj.check(gs.decodeIpnsDirection(ipnsDirection).getOpnsDirectionBlade().isSameSubspace(opnsDirection));
                    obj.check(gs.decodeIpnsDirection(ipnsDirection).getIpnsDirectionBlade().isSameSubspace(ipnsDirection));
                    obj.check(gs.decodeOpnsFlat(opnsFlat).getOpnsFlatBlade().isSameSubspace(opnsFlat));
                    obj.check(gs.decodeOpnsFlat(opnsFlat).getIpnsFlatBlade().isSameSubspace(ipnsFlat));
                    obj.check(gs.decodeIpnsFlat(ipnsFlat).getOpnsFlatBlade().isSameSubspace(opnsFlat));
                    obj.check(gs.decodeIpnsFlat(ipnsFlat).getIpnsFlatBlade().isSameSubspace(ipnsFlat));
                    obj.check(gs.decodeOpnsTangent(opnsTangent).getOpnsTangentBlade().isSameSubspace(opnsTangent));
                    obj.check(gs.decodeOpnsTangent(opnsTangent).getIpnsTangentBlade().isSameSubspace(ipnsTangent));
                    obj.check(gs.decodeIpnsTangent(ipnsTangent).getOpnsTangentBlade().isSameSubspace(opnsTangent));
                    obj.check(gs.decodeIpnsTangent(ipnsTangent).getIpnsTangentBlade().isSameSubspace(ipnsTangent));
                    obj.check(gs.decodeOpnsRound(opnsRound).getOpnsRoundBlade().isSameSubspace(opnsRound));
                    obj.check(gs.decodeOpnsRound(opnsRound).getIpnsRoundBlade().isSameSubspace(ipnsRound));
                    obj.check(gs.decodeIpnsRound(ipnsRound).getOpnsRoundBlade().isSameSubspace(opnsRound));
                    obj.check(gs.decodeIpnsRound(ipnsRound).getIpnsRoundBlade().isSameSubspace(ipnsRound));
                    obj.check(gs.opnsDirectionToFlat(opnsDirection, center).isSameSubspace(opnsFlat));
                    obj.check(gs.ipnsDirectionToFlat(ipnsDirection, center).isSameSubspace(ipnsFlat));
                    obj.check(gs.opnsDirectionToTangent(opnsDirection, center).isSameSubspace(opnsTangent));
                    obj.check(gs.ipnsDirectionToTangent(ipnsDirection, center).isSameSubspace(ipnsTangent));
                    obj.check(gs.opnsDirectionToRound(opnsDirection, center, radiusSquared).isSameSubspace(opnsRound));
                    obj.check(gs.ipnsDirectionToRound(ipnsDirection, center, radiusSquared).isSameSubspace(ipnsRound));
                    obj.check(gs.opnsFlatToDirection(opnsFlat).isSameSubspace(opnsDirection));
                    obj.check(gs.ipnsFlatToDirection(ipnsFlat).isSameSubspace(ipnsDirection));
                    obj.check(gs.opnsFlatToTangent(opnsFlat, center).isSameSubspace(opnsTangent));
                    obj.check(gs.ipnsFlatToTangent(ipnsFlat, center).isSameSubspace(ipnsTangent));
                    obj.check(gs.opnsFlatToRound(opnsFlat, radiusSquared, center).isSameSubspace(opnsRound));
                    obj.check(gs.ipnsFlatToRound(ipnsFlat, radiusSquared, center).isSameSubspace(ipnsRound));
                    obj.check(gs.opnsTangentToDirection(opnsTangent).isSameSubspace(opnsDirection));
                    obj.check(gs.ipnsTangentToDirection(ipnsTangent).isSameSubspace(ipnsDirection));
                    obj.check(gs.opnsTangentToFlat(opnsTangent).isSameSubspace(opnsFlat));
                    obj.check(gs.ipnsTangentToFlat(ipnsTangent).isSameSubspace(ipnsFlat));
                    obj.check(gs.opnsTangentToRound(opnsTangent, radiusSquared).isSameSubspace(opnsRound));
                    obj.check(gs.ipnsTangentToRound(ipnsTangent, radiusSquared).isSameSubspace(ipnsRound));
                end
            end
        end

        function validateSupportingSimplex(obj)
            %VALIDATESUPPORTINGSIMPLEX The supporting simplex points lie on the blade and rebuild it.
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 1:obj.VSpaceDimensions
                    center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                    radiusSquared = abs(rg.getFloat64(-10, 10));
                    attitude = obj.randomEuclideanSubspace(k, 0.1, 10.1);
                    opnsFlat = gs.opnsFlat(center, attitude);
                    opnsRound = gs.opnsRound(center, attitude, radiusSquared);
                    opnsFlatComponents = gs.decodeOpnsFlat(opnsFlat);
                    opnsRoundComponents = gs.decodeOpnsRound(opnsRound);
                    opnsFlatSimplex = num2cell(opnsFlatComponents.getSupportingSimplexPoints(), 1);
                    opnsRoundSimplex = num2cell(opnsRoundComponents.getSupportingSimplexPoints(), 1);
                    obj.check(nuga.validations.CGaGeometricSpaceValidations.allOf( ...
                        @(p) gs.opnsFlatContainsPoint(opnsFlat, p), opnsFlatSimplex));
                    obj.check(nuga.validations.CGaGeometricSpaceValidations.allOf( ...
                        @(p) gs.opnsRoundContainsPoint(opnsRound, p), opnsRoundSimplex));
                    opnsFlat2 = gs.opnsFlatFromPoints(obj.EuclideanSpaceBase, opnsFlatSimplex{:});
                    opnsRound2 = gs.opnsRealRound(obj.EuclideanSpaceBase, opnsRoundSimplex{:});
                    obj.check(opnsFlat.isSameSpan(opnsFlat2));
                    obj.check(opnsRound.isSameSpan(opnsRound2));
                end
            end
        end

        % ------------------------------------------------------------------ versors
        function validateTranslationVersor(obj)
            %VALIDATETRANSLATIONVERSOR The translation versor maps blades through points to blades through translated points.
            n = obj.VSpaceDimensions;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                translationVector = rg.getMathNetRealVector(n, 10);
                versor = obj.GeometricSpace.translation(translationVector);
                center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                points1 = obj.randomPointsAround(center, n);
                points2 = cellfun(@(p) nuga.validations.CgaCommon.applyTranslation(p, translationVector), ...
                    points1, 'UniformOutput', false);
                for k = 1:n - 1
                    [opnsFlat2, ipnsFlat2, opnsRound2, ipnsRound2, opnsFlat3, ipnsFlat3, opnsRound3, ipnsRound3] = ...
                        obj.mappedPointBlades(versor, points1(1:k), points2(1:k));
                    obj.check(opnsFlat2.isSameSubspace(opnsFlat3));
                    obj.check(ipnsFlat2.isSameSubspace(ipnsFlat3));
                    obj.check(opnsRound2.isSameSubspace(opnsRound3));
                    obj.check(ipnsRound2.isSameSubspace(ipnsRound3));
                    if ~ipnsFlat2.isSameSubspace(ipnsFlat3)
                        % unreachable (the check above already failed); kept as in Python
                        fprintf('%s\n', ['Original Blade: ' ipnsFlat2.toCgaEoiText()]);
                        fprintf('\n');
                        fprintf('%s\n', [' Decoded Blade: ' ipnsFlat3.toCgaEoiText()]);
                        fprintf('\n');
                        obj.check(false);
                    end
                end
            end
        end

        function validateScalingVersor(obj)
            %VALIDATESCALINGVERSOR The scaling versor maps blades through points to blades through scaled points.
            n = obj.VSpaceDimensions;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                scalingFactor = rg.getFloat64(obj.VSpaceDimensions, 10);
                scalingCenter = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                versor = obj.GeometricSpace.scaling(scalingCenter, scalingFactor);
                center = rg.getMathNetRealVector(obj.VSpaceDimensions) * 3;
                points1 = obj.randomPointsAround(center, n);
                points2 = cellfun(@(p) nuga.validations.CgaCommon.applyUniformScaling(p, scalingFactor, scalingCenter), ...
                    points1, 'UniformOutput', false);
                for k = 1:n - 1
                    [opnsFlat2, ipnsFlat2, opnsRound2, ipnsRound2, opnsFlat3, ipnsFlat3, opnsRound3, ipnsRound3] = ...
                        obj.mappedPointBlades(versor, points1(1:k), points2(1:k));
                    obj.check(opnsFlat2.isSameSubspace(opnsFlat3));
                    obj.check(ipnsFlat2.isSameSubspace(ipnsFlat3));
                    obj.check(opnsRound2.isSameSubspace(opnsRound3));
                    obj.check(ipnsRound2.isSameSubspace(ipnsRound3));
                end
            end
        end

        function validateRotationVersor(obj)
            %VALIDATEROTATIONVERSOR The rotation versor maps blades through points to blades through rotated points.
            n = obj.VSpaceDimensions;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                rotMat = rg.getMathNetRotationMatrix(n);
                versor = obj.GeometricSpace.euclideanRotation(rotMat);
                center = rg.getMathNetRealVector(n) * 3;
                points1 = obj.randomPointsAround(center, n);
                points2 = cellfun(@(p) nuga.validations.CgaCommon.applyLinearMap(p, rotMat), ...
                    points1, 'UniformOutput', false);
                for k = 1:n - 1
                    [opnsFlat2, ipnsFlat2, opnsRound2, ipnsRound2, opnsFlat3, ipnsFlat3, opnsRound3, ipnsRound3] = ...
                        obj.mappedPointBlades(versor, points1(1:k), points2(1:k));
                    obj.check(opnsFlat2.isSameSubspace(opnsFlat3));
                    obj.check(ipnsFlat2.isSameSubspace(ipnsFlat3));
                    obj.check(opnsRound2.isSameSubspace(opnsRound3));
                    obj.check(ipnsRound2.isSameSubspace(ipnsRound3));
                end
            end
        end

        function validateHyperPlaneReflectionVersor(obj)
            %VALIDATEHYPERPLANEREFLECTIONVERSOR The hyperplane reflection versor (IPNS blades up to orientation).
            n = obj.VSpaceDimensions;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                normal = rg.getMathNetRealVector(n, 1);
                dist = rg.getFloat64(-5, 5);
                versor = obj.GeometricSpace.hyperPlaneReflection(normal, dist);
                center = rg.getMathNetRealVector(n) * 3;
                points1 = obj.randomPointsAround(center, n);
                points2 = cellfun(@(p) nuga.validations.CgaCommon.applyHyperPlaneReflection(p, dist, normal), ...
                    points1, 'UniformOutput', false);
                for k = 1:n - 1
                    [opnsFlat2, ipnsFlat2, opnsRound2, ipnsRound2, opnsFlat3, ipnsFlat3, opnsRound3, ipnsRound3] = ...
                        obj.mappedPointBlades(versor, points1(1:k), points2(1:k));
                    obj.check(opnsFlat2.isSameSubspace(opnsFlat3));
                    obj.check(ipnsFlat2.isSameUnorientedSubspace(ipnsFlat3));
                    obj.check(opnsRound2.isSameSubspace(opnsRound3));
                    obj.check(ipnsRound2.isSameUnorientedSubspace(ipnsRound3));
                end
            end
        end

        function validatePointReflectionVersor(obj)
            %VALIDATEPOINTREFLECTIONVERSOR The point reflection versor (IPNS blades up to orientation).
            n = obj.VSpaceDimensions;
            rg = obj.RandomGenerator;
            for i = 1:obj.Iterations %#ok<FXUP>
                reflectionCenter = rg.getMathNetRealVector(n, 5);
                versor = obj.GeometricSpace.pointReflection(reflectionCenter);
                center = rg.getMathNetRealVector(n) * 3;
                points1 = obj.randomPointsAround(center, n);
                points2 = cellfun(@(p) nuga.validations.CgaCommon.applyPointReflection(p, reflectionCenter), ...
                    points1, 'UniformOutput', false);
                for k = 1:n - 1
                    [opnsFlat2, ipnsFlat2, opnsRound2, ipnsRound2, opnsFlat3, ipnsFlat3, opnsRound3, ipnsRound3] = ...
                        obj.mappedPointBlades(versor, points1(1:k), points2(1:k));
                    obj.check(opnsFlat2.isSameSubspace(opnsFlat3));
                    obj.check(ipnsFlat2.isSameUnorientedSubspace(ipnsFlat3));
                    obj.check(opnsRound2.isSameSubspace(opnsRound3));
                    obj.check(ipnsRound2.isSameUnorientedSubspace(ipnsRound3));
                end
            end
        end

        function validateSphericalInversionVersor(obj)
            %VALIDATESPHERICALINVERSIONVERSOR Inversion maps flats to rounds and is an involution.
            n = obj.VSpaceDimensions;
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            E = obj.EuclideanSpaceBase;
            for i = 1:obj.Iterations %#ok<FXUP>
                invCenter = rg.getMathNetRealVector(n) * 2;
                invRadiusSq = rg.getFloat64(1, 5);
                versor = gs.sphericalInversion(invCenter, invRadiusSq);
                center = rg.getMathNetRealVector(n) * 3;
                points1 = cell(1, n);
                for j = 1:n
                    offset = rg.getMathNetRealVector(n, 1);
                    points1{j} = center + offset * rg.getFloat64(1, 3);
                end
                for k = 1:n - 1
                    pointArray1 = points1(1:k);
                    opnsFlat1 = gs.normalizeBlade(gs.opnsFlatFromPoints(E, pointArray1{:}));
                    ipnsFlat1 = gs.normalizeBlade(gs.ipnsFlatFromPoints(E, pointArray1{:}));
                    opnsRound1 = gs.normalizeBlade(gs.opnsRealRound(E, pointArray1{:}));
                    ipnsRound1 = gs.normalizeBlade(gs.ipnsRealRound(E, pointArray1{:}));
                    opnsFlat2 = gs.normalizeBlade(versor.mapSubspace(opnsFlat1));
                    ipnsFlat2 = gs.normalizeBlade(versor.mapSubspace(ipnsFlat1));
                    opnsRound2 = gs.normalizeBlade(versor.mapSubspace(opnsRound1));
                    ipnsRound2 = gs.normalizeBlade(versor.mapSubspace(ipnsRound1));
                    opnsFlat3 = gs.normalizeBlade(versor.mapSubspace(opnsFlat2));
                    ipnsFlat3 = gs.normalizeBlade(versor.mapSubspace(ipnsFlat2));
                    opnsRound3 = gs.normalizeBlade(versor.mapSubspace(opnsRound2));
                    ipnsRound3 = gs.normalizeBlade(versor.mapSubspace(ipnsRound2));
                    obj.check(gs.isRound(opnsFlat2));
                    obj.check(gs.isRound(ipnsFlat2));
                    obj.check(gs.isRoundOrTangent(opnsRound2));
                    obj.check(gs.isRoundOrTangent(ipnsRound2));
                    obj.check(opnsFlat3.isSameSubspace(opnsFlat1));
                    obj.check(ipnsFlat3.isSameSubspace(ipnsFlat1));
                    obj.check(opnsRound3.isSameSubspace(opnsRound1));
                    obj.check(ipnsRound3.isSameSubspace(ipnsRound1));
                end
            end
        end

        function validateTransversionVersor(obj)
            %VALIDATETRANSVERSIONVERSOR The transversion versor maps the OPNS and IPNS rounds through points.
            n = obj.VSpaceDimensions;
            gs = obj.GeometricSpace;
            rg = obj.RandomGenerator;
            E = obj.EuclideanSpaceBase;
            for i = 1:obj.Iterations %#ok<FXUP>
                tVec = rg.getMathNetRealVector(n);
                versor = gs.transversion(tVec);
                center = rg.getMathNetRealVector(n) * 3;
                points1 = obj.randomPointsAround(center, n);
                points2 = cellfun(@(p) nuga.validations.CgaCommon.applyConformalTransversion(p, tVec), ...
                    points1, 'UniformOutput', false);
                for k = 1:n - 1
                    pointArray1 = points1(1:k);
                    pointArray2 = points2(1:k);
                    opnsRound1 = gs.normalizeBlade(gs.opnsRealRound(E, pointArray1{:}));
                    ipnsRound1 = gs.normalizeBlade(gs.ipnsRealRound(E, pointArray1{:}));
                    opnsRound2 = gs.normalizeBlade(gs.opnsRealRound(E, pointArray2{:}));
                    ipnsRound2 = gs.normalizeBlade(gs.ipnsRealRound(E, pointArray2{:}));
                    opnsRound3 = gs.normalizeBlade(versor.mapSubspace(opnsRound1));
                    ipnsRound3 = gs.normalizeBlade(versor.mapSubspace(ipnsRound1));
                    obj.check(opnsRound2.isSameSubspace(opnsRound3));
                    obj.check(ipnsRound2.isSameSubspace(ipnsRound3));
                end
            end
        end

        function t = getRandomTangent(obj, k)
            %GETRANDOMTANGENT IPNS tangent at a random point with a random grade-k attitude.
            n = obj.VSpaceDimensions;
            center = obj.RandomGenerator.getMathNetRealVector(n);
            attitude = obj.randomEuclideanSubspace(k, 0.1, 10.1);
            t = obj.GeometricSpace.ipnsTangent(center, attitude);
        end

        function validateFactorOutVector(obj)
            %VALIDATEFACTOROUTVECTOR B _| (B . x)^-1 equals the inverse projection of x on B (Sylvester space).
            n = obj.VSpaceDimensions;
            rg = obj.RandomGenerator;
            space = nuga.SylvesterQuadraticSpace.sylvester(rg.getMathNetRealSymmetricDenseMatrix(obj.VSpaceDimensions));
            for i = 1:obj.Iterations %#ok<FXUP>
                for k = 1:n
                    blade = space.randomSubspace(k, rg.Generator, -5, 5);
                    vector = space.randomVector(rg.Generator, -5, 5);
                    result1 = blade.gaRcp(blade.vectorLeftContraction(vector.toVector()).gaInverse());
                    result2 = blade.inverseProjectionOfVector(vector.toVector());
                    obj.check(result1.isSameSubspace(result2));
                end
            end
        end

        % ------------------------------------------------------------------ drivers
        function validateAll(obj, minDimensions, maxDimensions)
            %VALIDATEALL C# ValidateAll: every check for n = minDimensions..maxDimensions (2..15); stops at the first failed check.
            if nargin < 2 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 3 || isempty(maxDimensions), maxDimensions = 15; end
            for n = minDimensions:maxDimensions
                obj.initSpaces(n, true);
                for c = 1:numel(obj.CHECKS)
                    obj.(obj.CHECKS{c})();
                end
            end
        end

        function failures = run(obj, minDimensions, maxDimensions)
            %RUN Every check for every dimension; struct array (N, Check, Error) with one entry per failure.
            %   run(minDimensions = 2, maxDimensions = 15). Error is "<Type> at line <line>: <message>",
            %   the line being the deepest frame of the check method (MATLAB file lines).
            %   validateEmbedEuclideanSubspace is skipped for the Witt space (it compares GA text,
            %   whose basis indices depend on the canonical layout).
            if nargin < 2 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 3 || isempty(maxDimensions), maxDimensions = 15; end
            failures = struct('N', {}, 'Check', {}, 'Error', {});
            isWitt = strcmp(obj.SpaceClass, nuga.validations.CGaGeometricSpaceValidations.WittClass);
            for n = minDimensions:maxDimensions
                obj.initSpaces(n);
                for c = 1:numel(obj.CHECKS)
                    name = obj.CHECKS{c};
                    if strcmp(name, 'validateEmbedEuclideanSubspace') && isWitt
                        continue;  % compares GA text, whose basis indices depend on the canonical layout
                    end
                    try
                        obj.(name)();
                    catch ME
                        line = nuga.validations.CGaGeometricSpaceValidations.failureLine(ME, name, true);
                        failures(end + 1) = struct('N', n, 'Check', name, 'Error', sprintf('%s at line %d: %s', ...
                            nuga.validations.CrossRepCommon.exceptionTypeName(ME), line, ME.message)); %#ok<AGROW>
                    end
                end
            end
        end
    end

    % =====================================================================
    methods (Static)
        function [bad, failures] = runCgaGeometricSpaceValidations(minDimensions, maxDimensions)
            %RUNCGAGEOMETRICSPACEVALIDATIONS The "cga-geometric-space-validations" command-line suite (validations/__main__.py).
            %   runCgaGeometricSpaceValidations(minDimensions = 2, maxDimensions = 8) runs run() on the
            %   canonical and on the Witt space, prints "<Space> n=<n> <check>: <error>" for every
            %   failure and "cga-geometric-space-validations: <bad> unexpected failures", and returns
            %   the failure count (and a struct array Space, N, Check, Error).
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            bad = 0;
            failures = struct('Space', {}, 'N', {}, 'Check', {}, 'Error', {});
            spaceClasses = {nuga.validations.CGaGeometricSpaceValidations.CanonicalClass, ...
                nuga.validations.CGaGeometricSpaceValidations.WittClass};
            for s = 1:numel(spaceClasses)
                spaceName = spaceClasses{s}(find(spaceClasses{s} == '.', 1, 'last') + 1:end);
                f = nuga.validations.CGaGeometricSpaceValidations(spaceClasses{s}).run(minDimensions, maxDimensions);
                for j = 1:numel(f)
                    fprintf('%s n=%d %s: %s\n', spaceName, f(j).N, f(j).Check, f(j).Error);
                    failures(end + 1) = struct('Space', spaceName, 'N', f(j).N, 'Check', f(j).Check, ...
                        'Error', f(j).Error); %#ok<AGROW>
                    bad = bad + 1;
                end
            end
            fprintf('cga-geometric-space-validations: %d unexpected failures\n', bad);
        end
    end

    methods (Hidden)
        function check(obj, condition, message) %#ok<INUSL>
            %CHECK nuga.validations.CgaCommon.check (raises nuga:AssertionError unless condition).
            if nargin < 3
                nuga.validations.CgaCommon.check(condition);
            else
                nuga.validations.CgaCommon.check(condition, message);
            end
        end

        function checkEqual(obj, actual, expected, message) %#ok<INUSL>
            %CHECKEQUAL nuga.validations.CgaCommon.checkEqual (raises unless actual equals expected).
            if nargin < 4
                nuga.validations.CgaCommon.checkEqual(actual, expected);
            else
                nuga.validations.CgaCommon.checkEqual(actual, expected, message);
            end
        end

        function checkApprox(obj, actual, expected, tolerance, message)
            %CHECKAPPROX nuga.validations.CgaCommon.checkApprox, reported first to ApproxObserver when set.
            if isa(obj.ApproxObserver, 'function_handle')
                obj.ApproxObserver(actual, expected, tolerance);
            end
            if nargin < 5
                nuga.validations.CgaCommon.checkApprox(actual, expected, tolerance);
            else
                nuga.validations.CgaCommon.checkApprox(actual, expected, tolerance, message);
            end
        end

        function s = randomEuclideanSubspace(obj, k, lo, hi)
            %RANDOMEUCLIDEANSUBSPACE EuclideanSpaceBase.randomSubspace(k, RandomGenerator, lo, hi).
            s = obj.EuclideanSpaceBase.randomSubspace(k, obj.RandomGenerator.Generator, lo, hi);
        end

        function points = randomPointsAround(obj, center, count)
            %RANDOMPOINTSAROUND Python [center + rg.get_math_net_real_vector(n) for _ in range(count)] (1 x count cell).
            n = obj.VSpaceDimensions;
            points = cell(1, count);
            for j = 1:count
                points{j} = center + obj.RandomGenerator.getMathNetRealVector(n);
            end
        end

        function [opnsFlat2, ipnsFlat2, opnsRound2, ipnsRound2, opnsFlat3, ipnsFlat3, opnsRound3, ipnsRound3] = ...
                mappedPointBlades(obj, versor, pointArray1, pointArray2)
            %MAPPEDPOINTBLADES The normalized blades of the shared versor-check body (Python repeats it inline).
            %   *2 are built through pointArray2 (the mapped points), *3 are versor images of the
            %   blades through pointArray1, in the Python statement order.
            gs = obj.GeometricSpace;
            E = obj.EuclideanSpaceBase;
            opnsFlat1 = gs.normalizeBlade(gs.opnsFlatFromPoints(E, pointArray1{:}));
            ipnsFlat1 = gs.normalizeBlade(gs.ipnsFlatFromPoints(E, pointArray1{:}));
            opnsRound1 = gs.normalizeBlade(gs.opnsRealRound(E, pointArray1{:}));
            ipnsRound1 = gs.normalizeBlade(gs.ipnsRealRound(E, pointArray1{:}));
            opnsFlat2 = gs.normalizeBlade(gs.opnsFlatFromPoints(E, pointArray2{:}));
            ipnsFlat2 = gs.normalizeBlade(gs.ipnsFlatFromPoints(E, pointArray2{:}));
            opnsRound2 = gs.normalizeBlade(gs.opnsRealRound(E, pointArray2{:}));
            ipnsRound2 = gs.normalizeBlade(gs.ipnsRealRound(E, pointArray2{:}));
            opnsFlat3 = gs.normalizeBlade(versor.mapSubspace(opnsFlat1));
            ipnsFlat3 = gs.normalizeBlade(versor.mapSubspace(ipnsFlat1));
            opnsRound3 = gs.normalizeBlade(versor.mapSubspace(opnsRound1));
            ipnsRound3 = gs.normalizeBlade(versor.mapSubspace(ipnsRound1));
        end
    end

    methods (Static, Hidden)
        function tf = allOf(predicate, items)
            %ALLOF Python all(map(predicate, items)) over a cell array (stops at the first false).
            tf = true;
            for j = 1:numel(items)
                if ~predicate(items{j})
                    tf = false;
                    return;
                end
            end
        end

        function line = failureLine(ME, name, fallbackToDeepest)
            %FAILURELINE Line of the deepest stack frame of method name (Python traceback lookup).
            %   Without such a frame: the deepest frame's line when fallbackToDeepest, else -1.
            line = -1;
            for j = 1:numel(ME.stack)
                frameName = ME.stack(j).name;
                if strcmp(frameName, name) || endsWith(frameName, ['.' name])
                    line = ME.stack(j).line;
                    return;
                end
            end
            if fallbackToDeepest && ~isempty(ME.stack)
                line = ME.stack(1).line;
            end
        end
    end
end
