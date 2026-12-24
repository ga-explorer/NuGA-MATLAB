classdef CanonicalCGaValidations < handle
    %CANONICALCGAVALIDATIONS FluentAssertions checks of the CGA encoders, decoders and versors.
    %   Port of validations/canonical_cga_validations.py (C#
    %   Validations/Geometry/CanonicalCGaValidations.cs), one Euclidean dimension at a time (C#
    %   runs n = 4..14 conformal dimensions, ten repetitions each). Every check takes the space
    %   and, for the decoder checks, a second space used to decode; both are the same space here
    %   as in C#. The class also runs on nuga.geometry.WittCGaGeometricSpace (spaceClass) since
    %   the API is identical.
    %
    %   v = nuga.validations.CanonicalCGaValidations();          % canonical space, seed 10
    %   failures = v.run(4, 6, 2);       % struct array (N, Check, Error), first error of each check
    %   bad = nuga.validations.CanonicalCGaValidations.runCanonicalCgaValidations(2, 4);
    %
    %   Porting notes
    %   - The space class is given by its class name (Python passes the class object).
    %   - CHECKS is a struct array (Name, Arity) with the MATLAB method names; Arity 1 checks
    %     take (space, euclideanDim), Arity 2 checks (space, decoder, euclideanDim).
    %   - Python _print is the Hidden printIfVerbose (a method named print would overload the
    %     MATLAB builtin).
    %   - "x is not None" checks are ~isempty(x); indices in check messages are 1-based.
    %   - checkApprox forwards to nuga.validations.CgaCommon.checkApprox; when the Hidden
    %     ApproxObserver is a function handle it is first called as f(actual, expected, tolerance)
    %     (MATLAB-only test hook; the Python reference generator patches check_approx instead).

    properties (SetAccess = protected)
        SpaceClass          % class name of the CGA space (default 'nuga.geometry.CanonicalCGaGeometricSpace')
        RandomGenerator     % nuga.validations.CgaRandom(seed)
        Verbose             % print the GA texts of validateIpnsPoints
    end

    properties (Hidden)
        ApproxObserver = [] % [] or @(actual, expected, tolerance), called by checkApprox (test hook)
    end

    properties (Constant)
        % The checks in the C# order: method name and arity (1: (space, dim), 2: (space, decoder, dim)).
        CHECKS = struct('Name', { ...
            'validateIpnsPoints', 'validateCgaBasisVectors', 'validateCgaPointConstruction', ...
            'validateCgaPointNullCondition', 'validateMusicalIsomorphism', 'validateTranslationVersor', ...
            'validateDilationVersor', 'validateRotationVersor', 'validateVersorComposition', ...
            'validateVersorInverse', 'validateBivectorSimilitude', 'validatePointTranslation', ...
            'validateSphereDilation', 'validatePlaneReflection', 'validatePointReflection', ...
            'validateOriginReflection', 'validatePointInversion', 'validateCircularRotation', ...
            'validateEmbedEuclideanSimilitude', 'validateTranslationFromPoints', ...
            'validateDilationAboutArbitraryCenter', 'validateScaledRigidBodyMotion', ...
            'validateCircleReflection', 'validateRotationAroundPoint2d', 'validateRotationAroundAxis3d', ...
            'validateRotationFromQuaternion', 'validateMotorFromDualQuaternion', 'validateProjectionOnPlane', ...
            'validateRejectionFromPlane', 'validatePointPlaneDistance', 'validateContractionConsistency', ...
            'validateCircleConstruction', 'validatePointPairConstruction', 'validateLineConstruction', ...
            'validatePgaTranslation', 'validatePgaRotation', 'validatePgaPlaneReflection', ...
            'validatePgaPointReflection', 'validatePgaLineReflection', 'validatePgaGlideReflection', ...
            'validatePgaMotorToAlignPlanes', 'validatePgaScrewMotion', 'validatePgaRotationAroundAxis3d', ...
            'validatePgaMotorFromDualQuaternion', 'validateTransversion', 'validateScrewMotion', ...
            'validateLoxodromicTransformation', 'validateDecoderKindConsistency', ...
            'validateDecodeEncodeSymmetry', 'validateHyperSphereVsRoundDecoder'}, ...
            'Arity', {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ...
            1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2})
    end

    % =====================================================================
    methods
        function obj = CanonicalCGaValidations(spaceClass, seed, verbose)
            %CANONICALCGAVALIDATIONS CanonicalCGaValidations(spaceClass = canonical, seed = 10, verbose = false).
            if nargin < 1 || isempty(spaceClass)
                spaceClass = 'nuga.geometry.CanonicalCGaGeometricSpace';
            end
            if nargin < 2 || isempty(seed), seed = 10; end
            if nargin < 3 || isempty(verbose), verbose = false; end
            obj.SpaceClass = char(spaceClass);
            obj.RandomGenerator = nuga.validations.CgaRandom(seed);
            obj.Verbose = logical(verbose);
        end

        function validateAll(obj, minN, maxN, repeats)
            %VALIDATEALL C# ValidateAll (n = conformal dimensions, 4..14, 10 repeats): stops at the first failed check.
            if nargin < 2 || isempty(minN), minN = 4; end
            if nargin < 3 || isempty(maxN), maxN = 14; end
            if nargin < 4 || isempty(repeats), repeats = 10; end
            for n = minN:maxN
                space = obj.getGeometricSpace(n);
                for r = 1:repeats %#ok<FXUP>
                    for c = 1:numel(obj.CHECKS)
                        obj.runCheck(obj.CHECKS(c), space, n);
                    end
                end
            end
        end

        function failures = run(obj, minN, maxN, repeats)
            %RUN Every check; struct array (N, Check, Error) with the first error of each failing check.
            %   run(minN = 4, maxN = 14, repeats = 10); a check that failed for n is not run again for n.
            %   Error is "<Type> at line <line>: <message>", the line of the deepest frame of the
            %   check method (MATLAB file lines; -1 without such a frame).
            if nargin < 2 || isempty(minN), minN = 4; end
            if nargin < 3 || isempty(maxN), maxN = 14; end
            if nargin < 4 || isempty(repeats), repeats = 10; end
            failures = struct('N', {}, 'Check', {}, 'Error', {});
            for n = minN:maxN
                space = obj.getGeometricSpace(n);
                for r = 1:repeats %#ok<FXUP>
                    for c = 1:numel(obj.CHECKS)
                        name = obj.CHECKS(c).Name;
                        if any([failures.N] == n & strcmp({failures.Check}, name))
                            continue;
                        end
                        try
                            obj.runCheck(obj.CHECKS(c), space, n);
                        catch ME
                            line = nuga.validations.CGaGeometricSpaceValidations.failureLine(ME, name, false);
                            failures(end + 1) = struct('N', n, 'Check', name, 'Error', sprintf('%s at line %d: %s', ...
                                nuga.validations.CrossRepCommon.exceptionTypeName(ME), line, ME.message)); %#ok<AGROW>
                        end
                    end
                end
            end
        end

        function space = getGeometricSpace(obj, n)
            %GETGEOMETRICSPACE The CGA space of conformal dimension n (Euclidean dimension n - 2).
            space = feval([obj.SpaceClass '.create'], n - 2);
        end

        function vec = getRandomNonZeroVector(obj, n, scale)
            %GETRANDOMNONZEROVECTOR A random vector (entries in scale*[-1, 1)) of norm at least 1e-6.
            if nargin < 3 || isempty(scale), scale = 1.0; end
            while true
                vec = obj.RandomGenerator.getMathNetRealVector(n, scale);
                if ~(nuga.validations.CgaCommon.l2(vec) < 1e-6)
                    break;
                end
            end
        end

        function p = getRandomPoint(obj, n)
            %GETRANDOMPOINT A random point with entries in [-5, 5).
            p = obj.RandomGenerator.getMathNetRealVector(n, 5.0);
        end

        function r = getRandomSquaredRadius(obj)
            %GETRANDOMSQUAREDRADIUS A random squared radius in [0.1, 10.1).
            r = obj.RandomGenerator.nextDouble() * 10.0 + 0.1;
        end

        % ------------------------------------------------------------------ basic encodings
        function validateIpnsPoints(obj, space, euclideanDim)
            %VALIDATEIPNSPOINTS Prints the CGA texts of the outer product of two points when Verbose (nothing to do otherwise).
            if ~obj.Verbose
                return;             % Witt blades have no CGA text methods
            end
            vgaPoint1 = obj.RandomGenerator.getMathNetRealVector(euclideanDim);
            ipnsPoint1 = space.point(vgaPoint1);
            vgaPoint2 = obj.RandomGenerator.getMathNetRealVector(euclideanDim);
            ipnsPoint2 = space.point(vgaPoint2);
            obj.printIfVerbose(ipnsPoint1.gaOp(ipnsPoint2).toCgaEpnText());
            obj.printIfVerbose();
            obj.printIfVerbose(ipnsPoint1.gaOp(ipnsPoint2).toCgaEpnLatex());
            obj.printIfVerbose();
            obj.printIfVerbose(ipnsPoint1.gaOp(ipnsPoint2).toCgaEoiText());
            obj.printIfVerbose();
            obj.printIfVerbose(ipnsPoint1.gaOp(ipnsPoint2).toCgaEoiLatex());
            obj.printIfVerbose();
        end

        function validateCgaBasisVectors(obj, space, euclideanDim) %#ok<INUSD>
            %VALIDATECGABASISVECTORS e_o and e_inf are null and e_o . e_inf = -1.
            eo = space.eo();
            ei = space.ei();
            eoDotEo = space.MinkowskiSpaceBase.innerProduct(eo.toVector(), eo.toVector());
            obj.checkApprox(eoDotEo, 0.0, space.Tolerances.Geometric, 'e_o should be null');
            eiDotEi = space.MinkowskiSpaceBase.innerProduct(ei.toVector(), ei.toVector());
            obj.checkApprox(eiDotEi, 0.0, space.Tolerances.Geometric, 'e_∞ should be null');
            eoDotEi = space.MinkowskiSpaceBase.innerProduct(eo.toVector(), ei.toVector());
            obj.checkApprox(eoDotEi, -1.0, space.Tolerances.Geometric, 'e_o · e_∞ should be -1');
        end

        function validateCgaPointConstruction(obj, space, euclideanDim)
            %VALIDATECGAPOINTCONSTRUCTION A CGA point is a vector whose Euclidean part is the point.
            p = obj.getRandomPoint(euclideanDim);
            cgaPoint = space.point(p);
            obj.checkEqual(cgaPoint.SubspaceDimensions, 1, 'CGA point should be grade 1');
            euclideanPart = space.getCgaEuclideanPart(cgaPoint);
            extractedPoint = euclideanPart.toVector();
            for i = 1:euclideanDim
                obj.checkApprox(extractedPoint(i), p(i), space.Tolerances.Geometric, ...
                    'Euclidean part of CGA point should match original');
            end
        end

        function validateCgaPointNullCondition(obj, space, euclideanDim)
            %VALIDATECGAPOINTNULLCONDITION A CGA point is a null vector.
            p = obj.getRandomPoint(euclideanDim);
            cgaPoint = space.point(p);
            pointVector = cgaPoint.toVector();
            normSq = space.MinkowskiSpaceBase.innerProduct(pointVector, pointVector);
            obj.checkApprox(normSq, 0.0, space.Tolerances.Geometric * 10, 'CGA point should be a null vector');
        end

        % ------------------------------------------------------------------ hyperplanes and classification (not in CHECKS)
        function validateIpnsHyperPlaneConstruction(obj, space, decoder, euclideanDim)
            %VALIDATEIPNSHYPERPLANECONSTRUCTION The first reflection normal of a hyperplane reflection decodes as an IPNS flat.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            distance = obj.RandomGenerator.nextDouble() * 5.0;
            plane = space.hyperPlaneReflection(normal, distance);
            planeBlade = space.MinkowskiSpaceBase.vector(plane.ReflectionVectorsMatrix(:, 1));
            components = decoder.decodeIpnsHyperPlane(planeBlade);
            obj.checkEqual(components.Kind, nuga.geometry.CGaBladeKind.FLAT, 'IPNS hyperplane should decode as Flat');
            obj.checkApprox(components.SquaredRadius, 0.0, space.Tolerances.Geometric, 'Flat should have zero radius');
        end

        function validateOpnsHyperPlaneConstruction(obj, space, decoder, euclideanDim)
            %VALIDATEOPNSHYPERPLANECONSTRUCTION The dual of an IPNS hyperplane decodes as an OPNS flat.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            distance = obj.RandomGenerator.nextDouble() * 5.0;
            ipnsPlane = space.hyperPlaneReflection(normal, distance);
            ipnsBlade = space.MinkowskiSpaceBase.vector(ipnsPlane.ReflectionVectorsMatrix(:, 1));
            opnsPlane = ipnsBlade.gaDual();
            components = decoder.decodeOpnsHyperPlane(opnsPlane);
            obj.checkEqual(components.Kind, nuga.geometry.CGaBladeKind.FLAT, 'OPNS hyperplane should decode as Flat');
        end

        function validateHyperPlaneRoundTrip(obj, space, decoder, euclideanDim)
            %VALIDATEHYPERPLANEROUNDTRIP IPNS and OPNS hyperplane decodings agree on kind and weight.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            distance = obj.RandomGenerator.nextDouble() * 5.0;
            ipnsPlane = space.hyperPlaneReflection(normal, distance);
            ipnsBlade = space.MinkowskiSpaceBase.vector(ipnsPlane.ReflectionVectorsMatrix(:, 1));
            opnsPlane = ipnsBlade.gaDual();
            ipnsComponents = decoder.decodeIpnsHyperPlane(ipnsBlade);
            opnsComponents = decoder.decodeOpnsHyperPlane(opnsPlane);
            obj.checkEqual(ipnsComponents.Kind, opnsComponents.Kind);
            obj.checkApprox(ipnsComponents.getWeight(), opnsComponents.getWeight(), space.Tolerances.Geometric * 100);
        end

        function validateBladeClassification(obj, space, decoder, euclideanDim)
            %VALIDATEBLADECLASSIFICATION Spheres are rounds, zero spheres IPNS rounds, e_inf ^ I a direction.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            sphere = space.ipnsHyperSphere(center, rSq);
            obj.check(decoder.isRound(sphere), 'Sphere should be Round');
            obj.check(~(decoder.isFlat(sphere)), 'Sphere should not be Flat');
            obj.check(~(decoder.isTangent(sphere)), 'Sphere should not be Tangent');
            obj.check(~(decoder.isDirection(sphere)), 'Sphere should not be Direction');
            point = space.ipnsHyperSphere(center, 0.0);
            obj.check(decoder.isIpnsRound(point), 'Point should be IPNS Round');
            direction = space.ei();
            dirBlade = direction.gaOp(space.euclideanPseudoscalar());
            obj.check(decoder.isDirection(dirBlade), 'Ei ∧ E should be Direction');
        end

        function validateDirectionClassification(obj, space, euclideanDim)
            %VALIDATEDIRECTIONCLASSIFICATION E ^ e_inf is a direction and contains e_inf.
            decoder = space;
            euclideanDir = nuga.EuclideanQuadraticSpace.euclidean(euclideanDim).vector( ...
                obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1));
            cgaDir = space.euclideanSubspace(euclideanDir);
            direction = cgaDir.gaOp(space.ei());
            obj.check(decoder.isDirection(direction), 'E ∧ e_∞ should be Direction');
            obj.check(~(decoder.isFlat(direction)), 'Direction should not be Flat');
            obj.check(~(decoder.isRound(direction)), 'Direction should not be Round');
            obj.check(~(decoder.isTangent(direction)), 'Direction should not be Tangent');
            infWedgeDir = space.ei().gaOp(direction);
            obj.checkApprox(infWedgeDir.magnitudeSquared(), 0.0, space.Tolerances.Geometric * 100, ...
                '∞ ∧ (E ∧ ∞) should be zero');
            obj.check(direction.contains(space.ei()), 'Direction should have non-zero e_∞ component');
        end

        function validateFlatClassification(obj, space, decoder, euclideanDim)
            %VALIDATEFLATCLASSIFICATION A hyperplane normal vector is classified as a flat only.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            distance = obj.RandomGenerator.nextDouble() * 5.0;
            plane = space.hyperPlaneReflection(normal, distance);
            planeBlade = space.MinkowskiSpaceBase.vector(plane.ReflectionVectorsMatrix(:, 1));
            obj.check(decoder.isFlat(planeBlade), 'Hyperplane should be Flat');
            obj.check(~(decoder.isDirection(planeBlade)), 'Hyperplane should not be Direction');
            obj.check(~(decoder.isRound(planeBlade)), 'Hyperplane should not be Round');
            obj.check(~(decoder.isTangent(planeBlade)), 'Hyperplane should not be Tangent');
        end

        function validateTangentClassification(obj, space, decoder, euclideanDim)
            %VALIDATETANGENTCLASSIFICATION point ^ direction is a tangent or a round.
            center = obj.getRandomPoint(euclideanDim);
            point = space.point(center);
            euclideanDir = nuga.EuclideanQuadraticSpace.euclidean(euclideanDim).vector( ...
                obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1));
            cgaDir = space.euclideanSubspace(euclideanDir);
            tangent = point.gaOp(cgaDir);
            tangent.magnitudeSquared();
            nuga.validations.CgaCommon.checkBeOneOf(decoder.getBladeKind(tangent), ...
                nuga.geometry.CGaBladeKind.TANGENT, nuga.geometry.CGaBladeKind.ROUND);
        end

        function validateAttitudeExtraction(obj, space, decoder, euclideanDim)
            %VALIDATEATTITUDEEXTRACTION A hypersphere's attitude spans the whole Euclidean space.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            sphere = space.ipnsHyperSphere(center, rSq);
            attitude = decoder.decodeIpnsHyperSphereVgaAttitude(sphere);
            obj.checkEqual(attitude.SubspaceDimensions, euclideanDim, 'Sphere attitude should span full Euclidean space');
        end

        function validateWeightExtraction(obj, space, decoder, euclideanDim)
            %VALIDATEWEIGHTEXTRACTION A hypersphere decodes to its weight.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            weight = obj.RandomGenerator.nextDouble() * 2.0 + 0.5;
            sphere = space.ipnsHyperSphere(center, rSq, weight);
            decodedWeight = decoder.decodeIpnsHyperSphereWeight(sphere);
            obj.checkApprox(decodedWeight, weight, space.Tolerances.Geometric * 10, 'Decoded weight should match input weight');
        end

        function validateCenterExtraction(obj, space, decoder, euclideanDim)
            %VALIDATECENTEREXTRACTION A hypersphere decodes to its centre.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            sphere = space.ipnsHyperSphere(center, rSq);
            extractedCenter = decoder.decodeIpnsHyperSphereCenter(sphere);
            for i = 1:euclideanDim
                obj.checkApprox(extractedCenter(i), center(i), space.Tolerances.Geometric * 10, ...
                    'Extracted center should match input center');
            end
        end

        function validateRadiusExtraction(obj, space, decoder, euclideanDim)
            %VALIDATERADIUSEXTRACTION Real, imaginary and zero hyperspheres decode to their squared radius.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            realSphere = space.ipnsHyperSphere(center, rSq);
            decodedRSq = decoder.decodeIpnsHyperSphereSquaredRadius(realSphere);
            obj.checkApprox(decodedRSq, rSq, space.Tolerances.Geometric * 100, 'Real sphere radius should decode correctly');
            imagRSq = -obj.getRandomSquaredRadius();
            imagSphere = space.ipnsHyperSphere(center, imagRSq);
            decodedImagRSq = decoder.decodeIpnsHyperSphereSquaredRadius(imagSphere);
            obj.checkApprox(decodedImagRSq, imagRSq, space.Tolerances.Geometric * 100, ...
                'Imaginary sphere radius should decode correctly');
            pointSphere = space.ipnsHyperSphere(center, 0.0);
            decodedPointRSq = decoder.decodeIpnsHyperSphereSquaredRadius(pointSphere);
            obj.checkApprox(decodedPointRSq, 0.0, space.Tolerances.Geometric, 'Point sphere should have zero radius');
        end

        % ------------------------------------------------------------------ versors
        function validateTranslationVersor(obj, space, euclideanDim)
            %VALIDATETRANSLATIONVERSOR A translation is an even versor with unit scale.
            translation = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 3.0);
            translator = space.translation(translation);
            obj.checkEqual(mod(translator.Count, 2), 0, 'Translation should be even versor');
            obj.checkApprox(translator.ScalingFactor, 1.0, space.Tolerances.Geometric, 'Translation should preserve scale');
        end

        function validateRotationVersor(obj, space, euclideanDim)
            %VALIDATEROTATIONVERSOR 2D and 3D rotations are even versors (nothing is checked for n > 3).
            if euclideanDim ~= 2 && euclideanDim ~= 3
                return;
            end
            angle = nuga.validations.CgaCommon.rad(obj.RandomGenerator.nextDouble() * pi * 2);
            if euclideanDim == 2
                rotor = space.euclideanRotation2d(angle);
                obj.checkEqual(mod(rotor.Count, 2), 0, '2D rotation should be even versor');
                obj.checkApprox(rotor.ScalingFactor, 1.0, space.Tolerances.Geometric, 'Rotation should preserve scale');
            elseif euclideanDim == 3
                axis = [0; 0; 1];
                rotor = space.euclideanRotation3d(axis, angle);
                obj.checkEqual(mod(rotor.Count, 2), 0, '3D rotation should be even versor');
                obj.checkApprox(rotor.ScalingFactor, 1.0, space.Tolerances.Geometric, 'Rotation should preserve scale');
            end
        end

        function validateVersorComposition(obj, space, euclideanDim)
            %VALIDATEVERSORCOMPOSITION The composition of two translations is an even versor.
            t1 = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 2.0);
            t2 = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 2.0);
            translator1 = space.translation(t1);
            translator2 = space.translation(t2);
            composed = translator1.compose(translator2);
            obj.check(~isempty(composed));
            obj.checkEqual(mod(composed.Count, 2), 0, 'Composed translation should be even versor');
        end

        function validateVersorInverse(obj, space, euclideanDim)
            %VALIDATEVERSORINVERSE V * V^-1 has unit scale.
            translation = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 2.0);
            translator = space.translation(translation);
            inverse = translator.getInverse();
            obj.check(~isempty(inverse));
            identity = translator.compose(inverse);
            obj.checkApprox(identity.ScalingFactor, 1.0, space.Tolerances.Geometric * 10, 'V * V^(-1) should have unit scale');
        end

        function validateMusicalIsomorphism(obj, space, euclideanDim) %#ok<INUSD>
            %VALIDATEMUSICALISOMORPHISM The musical isomorphism maps e_inf to -e_o and e_o to -e_inf.
            musicalIso = space.musicalIsomorphism();
            obj.check(~isempty(musicalIso));
            ei = space.ei();
            eo = space.eo();
            mappedEi = ei.toVector();
            mappedEi(:) = musicalIso.mapVector(ei.toVector());
            expectedEiMap = eo.toVector() * -1.0;
            for i = 1:space.MinkowskiSpaceBase.Dimensions
                obj.checkApprox(mappedEi(i), expectedEiMap(i), space.Tolerances.Geometric * 100, ...
                    sprintf('Musical isomorphism should map e_∞ to -e_o [%d]', i));
            end
            mappedEo = eo.toVector();
            mappedEo(:) = musicalIso.mapVector(eo.toVector());
            expectedEoMap = ei.toVector() * -1.0;
            for i = 1:space.MinkowskiSpaceBase.Dimensions
                obj.checkApprox(mappedEo(i), expectedEoMap(i), space.Tolerances.Geometric * 100, ...
                    sprintf('Musical isomorphism should map e_o to -e_∞ [%d]', i));
            end
        end

        function validateEmbedEuclideanSimilitude(obj, space, euclideanDim)
            %VALIDATEEMBEDEUCLIDEANSIMILITUDE An embedded Euclidean rotation keeps its scale and fixes the origin.
            if euclideanDim < 2
                return;
            end
            euclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(euclideanDim);
            angle = nuga.validations.CgaCommon.rad(obj.RandomGenerator.nextDouble() * pi);
            rotationMatrix = zeros(euclideanDim, euclideanDim);
            for i = 1:euclideanDim
                rotationMatrix(i, i) = 1.0;
            end
            if euclideanDim >= 2
                rotationMatrix(1, 1) = angle.CosValue;
                rotationMatrix(1, 2) = -angle.SinValue;
                rotationMatrix(2, 1) = angle.SinValue;
                rotationMatrix(2, 2) = angle.CosValue;
            end
            euclideanSimilitude = euclideanSpace.similitudeFromSimilarityMatrix(rotationMatrix);
            cgaSimilitude = space.euclideanSimilitude(euclideanSimilitude);
            obj.check(~isempty(cgaSimilitude));
            obj.checkApprox(cgaSimilitude.ScalingFactor, euclideanSimilitude.ScalingFactor, space.Tolerances.Geometric, ...
                'Scaling factor should be preserved');
            origin = zeros(euclideanDim, 1);
            cgaOrigin = space.point(origin);
            mappedOrigin = cgaOrigin.toVector();
            mappedOrigin(:) = cgaSimilitude.mapVector(cgaOrigin.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(mappedOrigin, mappedOrigin);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'Embedded rotation should preserve null structure');
            mappedOriginEuclidean = mappedOrigin(1:euclideanDim);
            for i = 1:euclideanDim
                obj.checkApprox(mappedOriginEuclidean(i), 0.0, space.Tolerances.Geometric * 100, ...
                    sprintf('Embedded rotation should fix origin [%d]', i));
            end
        end

        function validateTranslationFromPoints(obj, space, euclideanDim)
            %VALIDATETRANSLATIONFROMPOINTS translationFromPoints(a, b) maps a to b.
            fromPoint = obj.getRandomPoint(euclideanDim);
            toPoint = obj.getRandomPoint(euclideanDim);
            translator = space.translationFromPoints(fromPoint, toPoint);
            obj.check(~isempty(translator));
            cgaFrom = space.point(fromPoint);
            mapped = cgaFrom.toVector();
            mapped(:) = translator.mapVector(cgaFrom.toVector());
            mappedEuclidean = mapped(1:euclideanDim);
            for i = 1:euclideanDim
                obj.checkApprox(mappedEuclidean(i), toPoint(i), space.Tolerances.Geometric * 100, ...
                    sprintf('Translation should map fromPoint to toPoint [%d]', i));
            end
        end

        function validateDilationAboutArbitraryCenter(obj, space, euclideanDim)
            %VALIDATEDILATIONABOUTARBITRARYCENTER A dilation about the sphere centre keeps the centre and scales the radius.
            center = obj.getRandomPoint(euclideanDim);
            scale = obj.RandomGenerator.nextDouble() * 2.0 + 0.5;
            rSq = obj.getRandomSquaredRadius();
            sphere = space.ipnsHyperSphere(center, rSq);
            dilator = space.dilation(scale, center);
            mappedSphere = dilator.mapSubspace(sphere);
            obj.check(~isempty(mappedSphere));
            decoder = space;
            components = decoder.decodeIpnsHyperSphere(mappedSphere);
            for i = 1:euclideanDim
                obj.checkApprox(components.Center(i), center(i), space.Tolerances.Geometric * 100, ...
                    sprintf('Dilation center should be preserved [%d]', i));
            end
            expectedRSq = rSq * scale * scale;
            obj.checkApprox(components.SquaredRadius, expectedRSq, space.Tolerances.Geometric * 100, ...
                'Radius should scale by factor squared about arbitrary center');
        end

        function validateContractionConsistency(obj, space, euclideanDim)
            %VALIDATECONTRACTIONCONSISTENCY Contractions of points are inner products and associate.
            if euclideanDim < 2
                return;
            end
            p1 = space.point(obj.getRandomPoint(euclideanDim));
            p2 = space.point(obj.getRandomPoint(euclideanDim));
            p3 = space.point(obj.getRandomPoint(euclideanDim));
            leftContraction = p1.leftContraction(p2);
            rightContraction = p1.rightContraction(p2);
            innerProduct = space.MinkowskiSpaceBase.innerProduct(p1.toVector(), p2.toVector());
            obj.checkEqual(leftContraction.SubspaceDimensions, 0, 'Left contraction of vectors should be scalar');
            obj.checkEqual(rightContraction.SubspaceDimensions, 0, 'Right contraction of vectors should be scalar');
            obj.checkApprox(leftContraction.Weight, innerProduct, space.Tolerances.Geometric * 100, ...
                'Left contraction of vectors should equal inner product');
            ab = p1.gaOp(p2);
            abcLeft = ab.leftContraction(p3);
            bC = p2.leftContraction(p3);
            aBc = p1.leftContraction(bC);
            obj.checkEqual(abcLeft.SubspaceDimensions, aBc.SubspaceDimensions, 'Contraction associativity should preserve grade');
            obj.checkApprox(abcLeft.Weight, aBc.Weight, space.Tolerances.Geometric * 100, ...
                'Left contraction should be associative: (a∧b)⌋c = a⌋(b⌋c)');
        end

        function validateBivectorSimilitude(obj, space, euclideanDim)
            %VALIDATEBIVECTORSIMILITUDE exp of the e1 ^ e2 blade is an even unit-scale versor keeping points null.
            if euclideanDim < 2
                return;
            end
            bivectorBasis = zeros(space.MinkowskiSpaceBase.Dimensions, 2);
            bivectorBasis(1, 1) = 1.0;
            bivectorBasis(2, 2) = 1.0;
            bivector = space.MinkowskiSpaceBase.subspace(bivectorBasis);
            angle = nuga.validations.CgaCommon.rad(obj.RandomGenerator.nextDouble() * pi);
            scaledBivector = bivector.times(angle.RadiansValue);
            similitude = space.MinkowskiSpaceBase.similitudeFromBivector(scaledBivector);
            obj.check(~isempty(similitude));
            obj.checkApprox(similitude.ScalingFactor, 1.0, space.Tolerances.Geometric, 'Bivector rotation should preserve scale');
            obj.checkEqual(mod(similitude.Count, 2), 0, 'Bivector rotation should be even versor');
            origin = zeros(euclideanDim, 1);
            cgaOrigin = space.point(origin);
            mappedOrigin = cgaOrigin.toVector();
            mappedOrigin(:) = similitude.mapVector(cgaOrigin.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(mappedOrigin, mappedOrigin);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'Bivector rotation should preserve null structure');
        end

        function validateProjectionOnPlane(obj, space, euclideanDim)
            %VALIDATEPROJECTIONONPLANE The foot point of a point on a hyperplane lies on it.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            distance = obj.RandomGenerator.nextDouble() * 3.0;
            point = obj.getRandomPoint(euclideanDim);
            planeVersor = space.hyperPlaneReflection(normal, distance);
            planeNormal = planeVersor.ReflectionVectorsMatrix(:, 1);
            planeBlade = space.MinkowskiSpaceBase.vector(planeNormal);
            % C# projects the CGA point onto the 1-D span of pi and subtracts an n-vector from the (n+2)-vector,
            % which throws in Math.NET. The foot point of `point` on the plane is the intended projection.
            projected = space.decodeIpnsFlatCenter(planeBlade, point);
            dot = nuga.validations.CgaCommon.dot(normal, projected) - distance;
            obj.checkApprox(dot, 0.0, space.Tolerances.Geometric * 100, 'Projected point should lie on plane');
        end

        function validateRejectionFromPlane(obj, space, euclideanDim)
            %VALIDATEREJECTIONFROMPLANE The rejection of a CGA point from a normal is orthogonal to it.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            point = obj.getRandomPoint(euclideanDim);
            planeBlade = space.MinkowskiSpaceBase.vector(normal);
            cgaPoint = space.point(point);
            rejected = planeBlade.rejectVector(cgaPoint.toVector());
            euclideanRejected = rejected(1:euclideanDim);
            dot = nuga.validations.CgaCommon.dot(normal, euclideanRejected);
            obj.checkApprox(dot, 0.0, space.Tolerances.Geometric * 100, 'Rejection should be orthogonal to plane normal');
        end

        function validatePointPlaneDistance(obj, space, euclideanDim)
            %VALIDATEPOINTPLANEDISTANCE distance * unit normal lies on the plane n . x = distance.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            normal = normal / nuga.validations.CgaCommon.l2(normal);  % C# omits this; n.(delta n) = delta needs a unit normal
            distance = obj.RandomGenerator.nextDouble() * 3.0 + 1.0;
            pointOnPlane = normal * distance;
            space.hyperPlaneReflection(normal, distance);   % must not throw
            distCheck = nuga.validations.CgaCommon.dot(normal, pointOnPlane) - distance;
            obj.checkApprox(distCheck, 0.0, space.Tolerances.Geometric * 10, 'Constructed point should lie on plane');
        end

        % ------------------------------------------------------------------ decoder checks (arity 2)
        function validateCircleConstruction(obj, space, decoder, euclideanDim)
            %VALIDATECIRCLECONSTRUCTION sphere ^ plane through its centre is an IPNS round of the same centre and radius.
            if euclideanDim < 3
                return;
            end
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            normal = normal / nuga.validations.CgaCommon.l2(normal);
            sphere = space.ipnsHyperSphere(center, rSq);
            plane = space.hyperPlaneReflection(normal, nuga.validations.CgaCommon.dot(center, normal));
            planeBlade = space.MinkowskiSpaceBase.vector(plane.ReflectionVectorsMatrix(:, 1));
            circle = sphere.gaOp(planeBlade);
            obj.check(~isempty(circle));
            obj.checkEqual(circle.SubspaceDimensions, 2, 'Circle should have grade 2 in IPNS');
            components = decoder.decodeIpnsRound(circle);
            obj.checkEqual(components.Kind, nuga.geometry.CGaBladeKind.ROUND);
            obj.checkApprox(components.SquaredRadius, rSq, space.Tolerances.Geometric * 100);
            for i = 1:euclideanDim
                obj.checkApprox(components.Center(i), center(i), space.Tolerances.Geometric * 100);
            end
        end

        function validatePointPairConstruction(obj, space, decoder, euclideanDim)
            %VALIDATEPOINTPAIRCONSTRUCTION p1 ^ p2 decodes to a round of radius |p1 - p2|/2 with endpoints p1, p2.
            p1 = obj.getRandomPoint(euclideanDim);
            p2 = obj.getRandomPoint(euclideanDim);
            while nuga.validations.CgaCommon.l2((p1 - p2)) < 1e-3
                p2 = obj.getRandomPoint(euclideanDim);
            end
            cp1 = space.point(p1);
            cp2 = space.point(p2);
            opnsPointPair = cp1.gaOp(cp2);
            obj.checkEqual(opnsPointPair.SubspaceDimensions, 2, 'OPNS point pair should have grade 2');
            components = decoder.decodeOpnsRound(opnsPointPair);
            obj.checkEqual(components.Kind, nuga.geometry.CGaBladeKind.ROUND, 'Point pair should decode as Round');
            expectedDistSq = nuga.validations.CgaCommon.dot((p1 - p2), p1 - p2);
            expectedRadiusSq = expectedDistSq / 4.0;
            obj.checkApprox(components.SquaredRadius, expectedRadiusSq, space.Tolerances.Geometric * 100, ...
                'Point pair squared radius should equal (distance/2)^2');
            [endpoint1, endpoint2] = components.getPointPairEndpoints();
            obj.check(~isempty(endpoint1));
            obj.check(~isempty(endpoint2));
            dist1 = nuga.validations.CgaCommon.l2((endpoint1 - p1)) + nuga.validations.CgaCommon.l2((endpoint2 - p2));
            dist2 = nuga.validations.CgaCommon.l2((endpoint1 - p2)) + nuga.validations.CgaCommon.l2((endpoint2 - p1));
            nearest = dist1;            % Python min(dist_1, dist_2): NaN-propagating, first wins ties
            if dist2 < dist1
                nearest = dist2;
            end
            obj.checkApprox(nearest, 0.0, space.Tolerances.Geometric * 100, 'Decoded endpoints should match input points');
        end

        function validateLineConstruction(obj, space, decoder, euclideanDim)
            %VALIDATELINECONSTRUCTION point ^ direction ^ e_inf is a grade-3 OPNS flat.
            point = obj.getRandomPoint(euclideanDim);
            direction = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            direction = direction / nuga.validations.CgaCommon.l2(direction);
            cgaPoint = space.point(point);
            euclideanDir = nuga.EuclideanQuadraticSpace.euclidean(euclideanDim).vector(direction);
            cgaDir = space.euclideanSubspace(euclideanDir);
            line = cgaPoint.gaOp(cgaDir).gaOp(space.ei());
            obj.check(~isempty(line));
            obj.checkEqual(line.SubspaceDimensions, 3, 'Line should have grade 3');
            components = decoder.decodeOpnsFlat(line);
            obj.checkEqual(components.Kind, nuga.geometry.CGaBladeKind.FLAT);
        end

        % ------------------------------------------------------------------ PGA versors and others
        function validatePgaTranslation(obj, space, euclideanDim)
            %VALIDATEPGATRANSLATION A PGA translation is an even versor.
            translation = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 2.0);
            pgaTranslator = space.pgaTranslation(translation);
            obj.check(~isempty(pgaTranslator));
            obj.checkEqual(mod(pgaTranslator.Count, 2), 0, 'PGA translation should be even versor');
        end

        function validatePgaRotation(obj, space, euclideanDim)
            %VALIDATEPGAROTATION A 2D PGA rotation about a point can be built.
            if euclideanDim < 2
                return;
            end
            angle = nuga.validations.CgaCommon.rad(obj.RandomGenerator.nextDouble() * pi);
            if euclideanDim == 2
                x = obj.RandomGenerator.nextDouble();
                y = obj.RandomGenerator.nextDouble();
                point = [x; y];
                pgaRotor = space.pgaEuclideanRotationAroundPoint2d(point, angle);
                obj.check(~isempty(pgaRotor));
            end
        end

        function validatePgaPlaneReflection(obj, space, euclideanDim)
            %VALIDATEPGAPLANEREFLECTION A PGA plane reflection is an odd versor.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            distance = obj.RandomGenerator.nextDouble() * 3.0;
            pgaReflector = space.pgaHyperPlaneReflection(normal, distance);
            obj.check(~isempty(pgaReflector));
            obj.checkEqual(mod(pgaReflector.Count, 2), 1, 'PGA plane reflection should be odd versor');
        end

        function validateTransversion(obj, space, euclideanDim)
            %VALIDATETRANSVERSION A transversion is an even versor.
            transversionVector = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 2.0);
            transversor = space.transversion(transversionVector);
            obj.check(~isempty(transversor));
            obj.checkEqual(mod(transversor.Count, 2), 0, 'Transversion should be even versor');
        end

        function validateDecoderKindConsistency(obj, space, decoder, euclideanDim)
            %VALIDATEDECODERKINDCONSISTENCY The kind predicates agree with getBladeKind; IPNS and OPNS kinds correspond.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            ipnsSphere = space.ipnsHyperSphere(center, rSq);
            kind = decoder.getBladeKind(ipnsSphere);
            if kind == nuga.geometry.CGaBladeKind.ROUND
                obj.check(decoder.isRound(ipnsSphere));
                obj.check(~(decoder.isFlat(ipnsSphere)));
                obj.check(~(decoder.isDirection(ipnsSphere)));
                obj.check(~(decoder.isTangent(ipnsSphere)));
            end
            opnsSphere = ipnsSphere.gaUndual();
            obj.checkEqual(decoder.getIpnsBladeKind(ipnsSphere), decoder.getOpnsBladeKind(opnsSphere), ...
                'IPNS and OPNS should have corresponding kinds');
        end

        function validateDecodeEncodeSymmetry(obj, space, decoder, euclideanDim)
            %VALIDATEDECODEENCODESYMMETRY decode -> encode -> decode keeps kind, radius, centre; the blades are proportional.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            ipnsSphere = space.ipnsHyperSphere(center, rSq);
            components = decoder.decodeIpnsHyperSphere(ipnsSphere);
            reconstructed = components.getIpnsRoundBlade();
            reComponents = decoder.decodeIpnsRound(reconstructed);
            obj.checkEqual(reComponents.Kind, components.Kind, 'Kind should be preserved');
            obj.checkApprox(reComponents.SquaredRadius, components.SquaredRadius, space.Tolerances.Geometric * 100, ...
                'Radius should be preserved');
            for i = 1:euclideanDim
                obj.checkApprox(reComponents.Center(i), components.Center(i), space.Tolerances.Geometric * 100, ...
                    'Center should be preserved');
            end
            reconstructedVector = reconstructed.toVector();
            originalVector = ipnsSphere.toVector();
            scaleRatio = 0.0;
            for i = 1:numel(originalVector)
                if abs(originalVector(i)) > space.Tolerances.Zero
                    scaleRatio = reconstructedVector(i) / originalVector(i);
                    break;
                end
            end
            for i = 1:numel(originalVector)
                if abs(originalVector(i)) > space.Tolerances.Zero
                    ratio = reconstructedVector(i) / originalVector(i);
                    obj.checkApprox(ratio, scaleRatio, space.Tolerances.Geometric * 100, ...
                        sprintf('Reconstructed vector component [%d] should be proportional to original', i));
                end
            end
        end

        function validateHyperSphereVsRoundDecoder(obj, space, decoder, euclideanDim)
            %VALIDATEHYPERSPHEREVSROUNDDECODER The hypersphere and the general round decoder agree.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            sphere = space.ipnsHyperSphere(center, rSq);
            hyperSphereComponents = decoder.decodeIpnsHyperSphere(sphere);
            roundComponents = decoder.decodeIpnsRound(sphere);
            obj.checkEqual(hyperSphereComponents.Kind, roundComponents.Kind, 'Specialized and general decoder should agree on kind');
            obj.checkApprox(hyperSphereComponents.SquaredRadius, roundComponents.SquaredRadius, ...
                space.Tolerances.Geometric * 100, 'Decoders should agree on radius');
            for i = 1:euclideanDim
                obj.checkApprox(hyperSphereComponents.Center(i), roundComponents.Center(i), ...
                    space.Tolerances.Geometric * 100, 'Decoders should agree on center');
            end
        end

        function validatePointTranslation(obj, space, euclideanDim)
            %VALIDATEPOINTTRANSLATION translation(t) maps the CGA point of p to the CGA point of p + t.
            rg = obj.RandomGenerator;
            p = rg.getMathNetRealVector(euclideanDim, 1) * rg.getFloat64(-10, 10);
            t = rg.getMathNetRealVector(euclideanDim, 1) * rg.getFloat64(-10, 10);
            q = p + t;
            cgaQ = space.translation(t).mapSubspace(space.point(p));
            cgaQeoScalar = cgaQ.getCgaVectorEoScalar();
            obj.checkEqual(cgaQ.Grade, 1, 'Expecting grade 1 blade');
            obj.check((cgaQeoScalar) > (1e-8));
            q1 = nuga.validations.CgaCommon.trimEnd(cgaQ.toVector(), 2) / cgaQeoScalar;
            p1 = q1 - t;
            obj.check(nuga.validations.CgaCommon.isNearZero((q1 - q), 1e-8), 'Translation result mismatch');
            obj.check(nuga.validations.CgaCommon.isNearZero((p1 - p), 1e-8), 'Translation result mismatch');
        end

        function validateSphereDilation(obj, space, euclideanDim)
            %VALIDATESPHEREDILATION scaling(s) multiplies the radius and the centre of spheres by s.
            originCenter = zeros(euclideanDim, 1);
            rSq = obj.getRandomSquaredRadius();
            scale = obj.RandomGenerator.nextDouble() * 2.0 + 0.5;
            originSphere = space.ipnsHyperSphere(originCenter, rSq);
            dilator = space.scaling(scale);
            mappedOriginSphere = dilator.mapSubspace(originSphere);
            obj.check(~isempty(mappedOriginSphere));
            obj.checkEqual(mappedOriginSphere.SubspaceDimensions, originSphere.SubspaceDimensions, 'Dilation should preserve grade');
            decoder = space;
            originComponents = decoder.decodeIpnsHyperSphere(mappedOriginSphere);
            expectedRSq = rSq * scale * scale;
            obj.checkApprox(originComponents.SquaredRadius, expectedRSq, space.Tolerances.Geometric * 100, ...
                'Dilated sphere radius should scale by factor squared');
            for i = 1:euclideanDim
                obj.checkApprox(originComponents.Center(i), 0.0, space.Tolerances.Geometric * 100, ...
                    'Origin-centered sphere should remain centered at origin after dilation');
            end
            offCenter = obj.getRandomPoint(euclideanDim);
            offCenterSphere = space.ipnsHyperSphere(offCenter, rSq);
            mappedOffCenterSphere = dilator.mapSubspace(offCenterSphere);
            offCenterComponents = decoder.decodeIpnsHyperSphere(mappedOffCenterSphere);
            obj.checkApprox(offCenterComponents.SquaredRadius, expectedRSq, space.Tolerances.Geometric * 100, ...
                'Off-center dilated sphere radius should also scale by factor squared');
            expectedCenter = offCenter * scale;
            for i = 1:euclideanDim
                obj.checkApprox(offCenterComponents.Center(i), expectedCenter(i), space.Tolerances.Geometric * 100, ...
                    'Off-center sphere center should scale from origin');
            end
        end

        function validatePlaneReflection(obj, space, euclideanDim)
            %VALIDATEPLANEREFLECTION A hyperplane reflection keeps points null; the midpoint lies on the plane.
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            normal = normal / nuga.validations.CgaCommon.l2(normal);
            distance = obj.RandomGenerator.nextDouble() * 3.0;
            point = obj.getRandomPoint(euclideanDim);
            reflector = space.hyperPlaneReflection(normal, distance);
            cgaPoint = space.point(point);
            reflected = cgaPoint.toVector();
            reflected(:) = reflector.mapVector(cgaPoint.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(reflected, reflected);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'Reflected point should remain null');
            reflectedEuclidean = reflected(1:euclideanDim);
            midpoint = (point + reflectedEuclidean) / 2.0;
            midPlaneDist = nuga.validations.CgaCommon.dot(normal, midpoint);
            obj.checkApprox(midPlaneDist, distance, space.Tolerances.Geometric * 100, ...
                'Midpoint of original and reflected point should lie on reflection plane');
            diff = reflectedEuclidean - point;
            diffProjNormal = nuga.validations.CgaCommon.dot(diff, normal) * normal;
            diffPerp = diff - diffProjNormal;
            obj.checkApprox(nuga.validations.CgaCommon.l2(diffPerp), 0.0, space.Tolerances.Geometric * 100, ...
                'Reflection displacement should be parallel to plane normal');
        end

        function validatePointInversion(obj, space, euclideanDim)
            %VALIDATEPOINTINVERSION Spherical inversion keeps points null and maps distance d to r^2/d.
            center = obj.getRandomPoint(euclideanDim);
            rSq = obj.getRandomSquaredRadius();
            point = obj.getRandomPoint(euclideanDim);
            while nuga.validations.CgaCommon.l2((point - center)) < 1e-3
                point = obj.getRandomPoint(euclideanDim);
            end
            inversion = space.sphericalInversion(center, rSq);
            cgaPoint = space.point(point);
            inverted = cgaPoint.toVector();
            inverted(:) = inversion.mapVector(cgaPoint.toVector());
            % relative to |v|^2: the inversion rescales the weight (C# uses an absolute tolerance)
            nullCheck = space.MinkowskiSpaceBase.innerProduct(inverted, inverted) / ...
                max(1.0, nuga.validations.CgaCommon.dot(inverted, inverted));
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'Inverted point should remain null');
            % C# reads the Euclidean rows without dividing by the e_o weight, which the inversion rescales.
            invertedEuclidean = inverted(1:euclideanDim) / (inverted(end) - inverted(end - 1));
            originalDist = nuga.validations.CgaCommon.l2((point - center));
            invertedDist = nuga.validations.CgaCommon.l2((invertedEuclidean - center));
            expectedInvertedDist = rSq / originalDist;
            obj.checkApprox(invertedDist, expectedInvertedDist, space.Tolerances.Geometric * 100, ...
                'Inverted point distance from center should follow inversion formula');
        end

        function validatePointReflection(obj, space, euclideanDim)
            %VALIDATEPOINTREFLECTION The centre of a point reflection is the midpoint of x and its image.
            center = obj.getRandomPoint(euclideanDim);
            target = obj.getRandomPoint(euclideanDim);
            reflector = space.pointReflection(center);
            cgaTarget = space.point(target);
            reflected = cgaTarget.toVector();
            reflected(:) = reflector.mapVector(cgaTarget.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(reflected, reflected);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'Reflected point should remain null');
            reflectedEuclidean = reflected(1:euclideanDim);
            midpoint = (target + reflectedEuclidean) / 2.0;
            for i = 1:euclideanDim
                obj.checkApprox(midpoint(i), center(i), space.Tolerances.Geometric * 100, ...
                    sprintf('Center should be midpoint of point and its point reflection [%d]', i));
            end
        end

        function validateOriginReflection(obj, space, euclideanDim)
            %VALIDATEORIGINREFLECTION The origin reflection maps x to -x.
            reflector = space.originReflection();
            point1 = obj.getRandomPoint(euclideanDim);
            p = space.point(point1);
            q = reflector.mapSubspace(p);
            q = q / q.getCgaVectorEoScalar();
            point2 = space.getCgaEuclideanPart(q);
            point2 = point2.toVector();
            obj.check(nuga.validations.CgaCommon.isNearZero(point1 + point2(1:euclideanDim)));
        end

        function validateCircularRotation(obj, space, euclideanDim)
            %VALIDATECIRCULARROTATION A circular rotation is even and fixes the points of its circle.
            if euclideanDim < 3
                return;
            end
            center = obj.getRandomPoint(euclideanDim);
            radius = sqrt(obj.getRandomSquaredRadius());
            normal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            angle = nuga.validations.CgaCommon.rad(obj.RandomGenerator.nextDouble() * pi);
            rotor = space.circularRotation(center, radius, normal, angle);
            obj.check(~isempty(rotor));
            obj.checkEqual(mod(rotor.Count, 2), 0, 'Circular rotation should be an even versor');
            % C# checks that the circle's centre is fixed, but the centre is not on the rotation axis. The
            % fixed set of the rotation is the circle itself (sphere & plane), so a point on it is checked.
            unit = normal / nuga.validations.CgaCommon.l2(normal);
            t = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            t = t - nuga.validations.CgaCommon.dot(t, unit) * unit;
            onCircle = center + radius * t / nuga.validations.CgaCommon.l2(t);
            cgaCenter = space.point(onCircle);
            mappedCenter = cgaCenter.toVector();
            mappedCenter(:) = rotor.mapVector(cgaCenter.toVector());
            mappedCenterEuclidean = mappedCenter(1:euclideanDim) / (mappedCenter(end) - mappedCenter(end - 1));
            for i = 1:euclideanDim
                obj.checkApprox(mappedCenterEuclidean(i), onCircle(i), space.Tolerances.Geometric * 100, ...
                    sprintf('Circular rotation should preserve points on its axis [%d]', i));
            end
        end

        function validateScaledRigidBodyMotion(obj, space, euclideanDim)
            %VALIDATESCALEDRIGIDBODYMOTION A scaled rigid-body motion keeps points null.
            if euclideanDim < 2
                return;
            end
            rg = obj.RandomGenerator;
            scale = rg.nextDouble() * 2.0 + 0.5;
            translation = rg.getMathNetRealVector(euclideanDim, 2.0);
            angle = nuga.validations.CgaCommon.rad(rg.nextDouble() * pi);
            planeNormal1 = rg.getMathNetRealVector(euclideanDim, 1);
            planeNormal1 = planeNormal1 / nuga.validations.CgaCommon.l2(planeNormal1);
            planeNormal2 = rg.getMathNetRealVector(euclideanDim, 1);
            planeNormal2 = planeNormal2 - nuga.validations.CgaCommon.dot(planeNormal2, planeNormal1) * planeNormal1;
            planeNormal2 = planeNormal2 / nuga.validations.CgaCommon.l2(planeNormal2);
            rotationPlane = nuga.EuclideanQuadraticSpace.euclidean(euclideanDim).subspace( ...
                nuga.validations.CgaCommon.columns(planeNormal1, planeNormal2));
            trs = space.scaledRigidBodyMotion(scale, translation, rotationPlane, 0.0, angle);
            obj.check(~isempty(trs));
            point = obj.getRandomPoint(euclideanDim);
            cgaPoint = space.point(point);
            mapped = cgaPoint.toVector();
            mapped(:) = trs.mapVector(cgaPoint.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(mapped, mapped);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'TRS should preserve null structure of CGA points');
        end

        function validateCircleReflection(obj, space, euclideanDim)
            %VALIDATECIRCLEREFLECTION A circle reflection keeps points null (relative to |v|^2).
            if euclideanDim < 3
                return;
            end
            sphereCenter = obj.getRandomPoint(euclideanDim);
            sphereRSq = obj.getRandomSquaredRadius();
            planeNormal = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1);
            planeNormal = planeNormal / nuga.validations.CgaCommon.l2(planeNormal);
            planeDist = nuga.validations.CgaCommon.dot(sphereCenter, planeNormal);
            planeBivector = nuga.EuclideanQuadraticSpace.euclidean(euclideanDim).vector(planeNormal).gaUndual();
            circleReflector = space.circleReflection(sphereCenter, sphereRSq, planeBivector, planeDist);
            obj.check(~isempty(circleReflector));
            point = obj.getRandomPoint(euclideanDim);
            cgaPoint = space.point(point);
            mapped = cgaPoint.toVector();
            mapped(:) = circleReflector.mapVector(cgaPoint.toVector());
            % relative to |v|^2: the reflection rescales the weight (C# uses an absolute tolerance)
            nullCheck = space.MinkowskiSpaceBase.innerProduct(mapped, mapped) / ...
                max(1.0, nuga.validations.CgaCommon.dot(mapped, mapped));
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 200, 'Circle reflection should preserve null structure');
        end

        function validateRotationAroundPoint2d(obj, space, euclideanDim)
            %VALIDATEROTATIONAROUNDPOINT2D A 2D rotation about a point fixes that point.
            if euclideanDim ~= 2
                return;
            end
            rg = obj.RandomGenerator;
            cx = rg.nextDouble() * 5.0;
            cy = rg.nextDouble() * 5.0;
            center = [cx; cy];
            angle = nuga.validations.CgaCommon.rad(rg.nextDouble() * pi * 2);
            rotor = space.euclideanRotationAroundPoint2d(center, angle);
            obj.check(~isempty(rotor));
            obj.checkEqual(mod(rotor.Count, 2), 0, 'Should be even versor');
            cgaCenter = space.point([center(1); center(2)]);
            mapped = cgaCenter.toVector();
            mapped(:) = rotor.mapVector(cgaCenter.toVector());
            mappedEuclidean = mapped(1:2);
            obj.checkApprox(mappedEuclidean(1), center(1), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(2), center(2), space.Tolerances.Geometric * 100);
        end

        function validateRotationAroundAxis3d(obj, space, euclideanDim)
            %VALIDATEROTATIONAROUNDAXIS3D A 3D rotation about an axis fixes the points of the axis.
            if euclideanDim ~= 3
                return;
            end
            axisPoint = obj.randomPoint3(5.0);
            axisDir = [0; 0; 1];
            angle = nuga.validations.CgaCommon.rad(obj.RandomGenerator.nextDouble() * pi * 2);
            rotor = space.euclideanRotationAroundAxis3d(axisPoint, axisDir, angle);
            obj.check(~isempty(rotor));
            obj.checkEqual(mod(rotor.Count, 2), 0, 'Should be even versor');
            testPoint = axisPoint + 2.0 * axisDir;
            cgaPoint = space.point([testPoint(1); testPoint(2); testPoint(3)]);
            mapped = cgaPoint.toVector();
            mapped(:) = rotor.mapVector(cgaPoint.toVector());
            mappedEuclidean = mapped(1:3);
            obj.checkApprox(mappedEuclidean(1), testPoint(1), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(2), testPoint(2), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(3), testPoint(3), space.Tolerances.Geometric * 100);
        end

        function validateRotationFromQuaternion(obj, space, euclideanDim)
            %VALIDATEROTATIONFROMQUATERNION A rotation from a unit quaternion is even and keeps points null.
            if euclideanDim ~= 3
                return;
            end
            rg = obj.RandomGenerator;
            w = rg.nextDouble();
            x = rg.nextDouble();
            y = rg.nextDouble();
            z = rg.nextDouble();
            quaternion = nuga.validations.CgaCommon.normalized(nuga.validations.CgaCommon.quat(w, x, y, z));
            rotor = space.euclideanRotationFromQuaternion3d(quaternion);
            obj.check(~isempty(rotor));
            obj.checkEqual(mod(rotor.Count, 2), 0, 'Should be even versor');
            origin = zeros(3, 1);
            cgaOrigin = space.point(origin);
            mapped = cgaOrigin.toVector();
            mapped(:) = rotor.mapVector(cgaOrigin.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(mapped, mapped);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100);
        end

        function validateMotorFromDualQuaternion(obj, space, euclideanDim)
            %VALIDATEMOTORFROMDUALQUATERNION The motor of a pure translation (1, 2, 3) maps the origin to (1, 2, 3).
            if euclideanDim ~= 3
                return;
            end
            rotation = nuga.validations.CgaCommon.normalized(nuga.validations.CgaCommon.quat(1, 0, 0, 0));
            translation = [1; 2; 3];
            dualQuaternion = nuga.geometry.DualQuaternion.fromTranslationRotation(translation, rotation);
            motor = space.motorFromDualQuaternion3d(dualQuaternion);
            obj.check(~isempty(motor));
            point = [0.0; 0.0; 0.0];
            cgaPoint = space.point(point);
            mapped = cgaPoint.toVector();
            mapped(:) = motor.mapVector(cgaPoint.toVector());
            dim = space.MinkowskiSpaceBase.Dimensions;
            eoScalar = mapped(dim) - mapped(dim - 1);
            mappedEuclidean = mapped(1:3) / eoScalar;
            obj.checkApprox(mappedEuclidean(1), 1.0, space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(2), 2.0, space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(3), 3.0, space.Tolerances.Geometric * 100);
        end

        function validateScrewMotion(obj, space, euclideanDim)
            %VALIDATESCREWMOTION A 3D screw motion moves axis points along the axis by the distance.
            if euclideanDim ~= 3  % C#: `< 3`, but screwMotion3d throws for n > 3
                return;
            end
            rg = obj.RandomGenerator;
            axisPoint = obj.randomPoint3(1.0);
            axisDir = [0; 0; 1];
            angle = nuga.validations.CgaCommon.rad(rg.nextDouble() * pi);
            distance = rg.nextDouble() * 2.0;
            screw = space.screwMotion3d(axisPoint, axisDir, angle, distance);
            obj.check(~isempty(screw));
            obj.checkEqual(mod(screw.Count, 2), 0, 'Screw motion should be even versor');
            testPoint = axisPoint + 1.0 * axisDir;
            cgaPoint = space.point([testPoint(1); testPoint(2); testPoint(3)]);
            mapped = cgaPoint.toVector();
            mapped(:) = screw.mapVector(cgaPoint.toVector());
            mappedEuclidean = mapped(1:3);
            expectedZ = testPoint(3) + distance;
            obj.checkApprox(mappedEuclidean(1), testPoint(1), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(2), testPoint(2), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(3), expectedZ, space.Tolerances.Geometric * 100);
        end

        function validateLoxodromicTransformation(obj, space, euclideanDim)
            %VALIDATELOXODROMICTRANSFORMATION A loxodromic transformation keeps points null.
            sourcePoint = obj.getRandomPoint(euclideanDim);
            sinkPoint = obj.getRandomPoint(euclideanDim);
            factor = obj.RandomGenerator.nextDouble() * 2.0;
            loxodromic = space.loxodromicTransformation(sourcePoint, sinkPoint, factor);
            obj.check(~isempty(loxodromic));
            testPoint = obj.getRandomPoint(euclideanDim);
            cgaPoint = space.point(testPoint);
            mapped = cgaPoint.toVector();
            mapped(:) = loxodromic.mapVector(cgaPoint.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(mapped, mapped);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'Loxodromic transformation should preserve null structure');
        end

        function validateDilationVersor(obj, space, euclideanDim)
            %VALIDATEDILATIONVERSOR scaling(s) is even and multiplies distances from the origin by s.
            scale = obj.RandomGenerator.nextDouble() * 3.0 + 0.5;
            dilator = space.scaling(scale);
            obj.checkEqual(mod(dilator.Count, 2), 0, 'Dilation should be even versor');
            point = obj.getRandomPoint(euclideanDim);
            originalDist = nuga.validations.CgaCommon.l2(point);
            if originalDist > 1e-6
                cgaPoint = space.point(point);
                mapped = cgaPoint.toVector();
                mapped(:) = dilator.mapVector(cgaPoint.toVector());
                n = space.MinkowskiSpaceBase.Dimensions;
                eoCoeff = mapped(n) - mapped(n - 1);
                if abs(eoCoeff) > space.Tolerances.Zero
                    mappedEuclidean = mapped(1:euclideanDim) / eoCoeff;
                    mappedDist = nuga.validations.CgaCommon.l2(mappedEuclidean);
                    expectedDist = originalDist * scale;
                    obj.checkApprox(mappedDist, expectedDist, space.Tolerances.Geometric * 100, ...
                        'Dilation should scale distance from origin by the scale factor');
                end
            end
        end

        function validatePgaPointReflection(obj, space, euclideanDim)
            %VALIDATEPGAPOINTREFLECTION A PGA point reflection fixes its centre p and maps x to 2p - x.
            point = obj.getRandomPoint(euclideanDim);
            cgaPoint = space.point(point);
            reflector = space.pgaPointReflection(point);
            reflected = cgaPoint.toVector();
            reflected(:) = reflector.mapVector(cgaPoint.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(reflected, reflected);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'PGA point reflection should preserve null structure');
            reflectedEuclidean = reflected(1:euclideanDim);
            for i = 1:euclideanDim
                obj.checkApprox(reflectedEuclidean(i), point(i), space.Tolerances.Geometric * 100, ...
                    sprintf('PGA point reflection should fix the center point [%d]', i));
            end
            offset = obj.RandomGenerator.getMathNetRealVector(euclideanDim, 1.0);
            nearbyPoint = point + offset;
            cgaNearby = space.point(nearbyPoint);
            reflectedNearby = cgaNearby.toVector();
            reflectedNearby(:) = reflector.mapVector(cgaNearby.toVector());
            reflectedNearbyEuclidean = reflectedNearby(1:euclideanDim);
            expectedNearby = point * 2.0 - nearbyPoint;  % C#: point * 2 - offset (that is 2p - x + p)
            for i = 1:euclideanDim
                obj.checkApprox(reflectedNearbyEuclidean(i), expectedNearby(i), space.Tolerances.Geometric * 100, ...
                    sprintf('PGA point reflection should map x to 2p - x [%d]', i));
            end
        end

        function validatePgaLineReflection(obj, space, euclideanDim)
            %VALIDATEPGALINEREFLECTION A 3D PGA line reflection fixes the points of the line.
            if euclideanDim ~= 3
                return;
            end
            pointOnLine = obj.randomPoint3(5.0);
            lineDir = [0; 0; 1];
            lineReflector = space.pgaLineReflection3d(pointOnLine, lineDir);
            obj.check(~isempty(lineReflector));
            testPoint = pointOnLine + 2.0 * lineDir;
            cgaPoint = space.point([testPoint(1); testPoint(2); testPoint(3)]);
            mapped = cgaPoint.toVector();
            mapped(:) = lineReflector.mapVector(cgaPoint.toVector());
            mappedEuclidean = mapped(1:3);
            obj.checkApprox(mappedEuclidean(1), testPoint(1), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(2), testPoint(2), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(3), testPoint(3), space.Tolerances.Geometric * 100);
        end

        function validatePgaGlideReflection(obj, space, euclideanDim)
            %VALIDATEPGAGLIDEREFLECTION A PGA glide reflection keeps points null.
            rg = obj.RandomGenerator;
            normal = rg.getMathNetRealVector(euclideanDim, 1);
            normal = normal / nuga.validations.CgaCommon.l2(normal);
            distance = rg.nextDouble() * 3.0;
            translation = rg.getMathNetRealVector(euclideanDim, 2.0);
            translation = translation - nuga.validations.CgaCommon.dot(translation, normal) * normal;
            if nuga.validations.CgaCommon.l2(translation) < 1e-3
                first = obj.getRandomNonZeroVector(euclideanDim);
                translation = first - normal * nuga.validations.CgaCommon.dot(normal, obj.getRandomNonZeroVector(euclideanDim));
            end
            glide = space.pgaGlideReflection(normal, distance, translation);
            obj.check(~isempty(glide));
            point = obj.getRandomPoint(euclideanDim);
            cgaPoint = space.point(point);
            mapped = cgaPoint.toVector();
            mapped(:) = glide.mapVector(cgaPoint.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(mapped, mapped);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'PGA glide reflection should preserve null structure');
        end

        function validatePgaMotorToAlignPlanes(obj, space, euclideanDim)
            %VALIDATEPGAMOTORTOALIGNPLANES The plane-aligning PGA motor keeps points null.
            rg = obj.RandomGenerator;
            normalA = rg.getMathNetRealVector(euclideanDim, 1);
            normalA = normalA / nuga.validations.CgaCommon.l2(normalA);
            distA = rg.nextDouble() * 3.0;
            normalB = rg.getMathNetRealVector(euclideanDim, 1);
            normalB = normalB / nuga.validations.CgaCommon.l2(normalB);
            distB = rg.nextDouble() * 3.0;
            motor = space.pgaMotorToAlignPlanes(normalA, distA, normalB, distB);
            obj.check(~isempty(motor));
            point = obj.getRandomPoint(euclideanDim);
            cgaPoint = space.point(point);
            mapped = cgaPoint.toVector();
            mapped(:) = motor.mapVector(cgaPoint.toVector());
            nullCheck = space.MinkowskiSpaceBase.innerProduct(mapped, mapped);
            obj.checkApprox(nullCheck, 0.0, space.Tolerances.Geometric * 100, 'PGA motor should preserve null structure');
        end

        function validatePgaScrewMotion(obj, space, euclideanDim)
            %VALIDATEPGASCREWMOTION A 3D PGA screw motion moves axis points along the axis by the distance.
            if euclideanDim ~= 3
                return;
            end
            rg = obj.RandomGenerator;
            axisPoint = obj.randomPoint3(5.0);
            axisDir = [0; 0; 1];
            angle = nuga.validations.CgaCommon.rad(rg.nextDouble() * pi);
            distance = rg.nextDouble() * 2.0;
            screw = space.pgaScrewMotion3d(axisPoint, axisDir, angle, distance);
            obj.check(~isempty(screw));
            obj.checkEqual(mod(screw.Count, 2), 0, 'PGA screw motion should be even versor');
            testPoint = axisPoint + 1.0 * axisDir;
            cgaPoint = space.point([testPoint(1); testPoint(2); testPoint(3)]);
            mapped = cgaPoint.toVector();
            mapped(:) = screw.mapVector(cgaPoint.toVector());
            mappedEuclidean = mapped(1:3);
            expectedZ = testPoint(3) + distance;
            obj.checkApprox(mappedEuclidean(1), testPoint(1), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(2), testPoint(2), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(3), expectedZ, space.Tolerances.Geometric * 100);
        end

        function validatePgaRotationAroundAxis3d(obj, space, euclideanDim)
            %VALIDATEPGAROTATIONAROUNDAXIS3D A 3D PGA rotation about an axis fixes the points of the axis.
            if euclideanDim ~= 3
                return;
            end
            axisPoint = obj.randomPoint3(5.0);
            axisDir = [0; 0; 1];
            angle = nuga.validations.CgaCommon.rad(obj.RandomGenerator.nextDouble() * pi);
            rotor = space.pgaEuclideanRotationAroundAxis3d(axisPoint, axisDir, angle);
            obj.check(~isempty(rotor));
            obj.checkEqual(mod(rotor.Count, 2), 0, 'Should be even versor');
            testPoint = axisPoint + 2.0 * axisDir;
            cgaPoint = space.point([testPoint(1); testPoint(2); testPoint(3)]);
            mapped = cgaPoint.toVector();
            mapped(:) = rotor.mapVector(cgaPoint.toVector());
            mappedEuclidean = mapped(1:3);
            obj.checkApprox(mappedEuclidean(1), testPoint(1), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(2), testPoint(2), space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(3), testPoint(3), space.Tolerances.Geometric * 100);
        end

        function validatePgaMotorFromDualQuaternion(obj, space, euclideanDim)
            %VALIDATEPGAMOTORFROMDUALQUATERNION The PGA motor of a pure translation (1, 2, 3) maps the origin to (1, 2, 3).
            if euclideanDim ~= 3
                return;
            end
            rotation = nuga.validations.CgaCommon.normalized(nuga.validations.CgaCommon.quat(1, 0, 0, 0));
            translation = [1; 2; 3];
            dualQuaternion = nuga.geometry.DualQuaternion.fromTranslationRotation(translation, rotation);
            motor = space.pgaMotorFromDualQuaternion3d(dualQuaternion);
            obj.check(~isempty(motor));
            point = [0.0; 0.0; 0.0];
            cgaPoint = space.point(point);
            mapped = cgaPoint.toVector();
            mapped(:) = motor.mapVector(cgaPoint.toVector());
            dim = space.MinkowskiSpaceBase.Dimensions;
            eoScalar = mapped(dim) - mapped(dim - 1);
            mappedEuclidean = mapped(1:3) / eoScalar;
            obj.checkApprox(mappedEuclidean(1), 1.0, space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(2), 2.0, space.Tolerances.Geometric * 100);
            obj.checkApprox(mappedEuclidean(3), 3.0, space.Tolerances.Geometric * 100);
        end
    end

    % =====================================================================
    methods (Static)
        function [bad, failures] = runCanonicalCgaValidations(minDimensions, maxDimensions)
            %RUNCANONICALCGAVALIDATIONS The "canonical-cga-validations" command-line suite (validations/__main__.py).
            %   runCanonicalCgaValidations(minDimensions = 2, maxDimensions = 8): Euclidean dimensions,
            %   run on conformal dimensions max(4, min + 2) .. min(14, max + 2) with 10 repeats.
            %   Prints "n=<n> <check>: <error>" for every failure and
            %   "canonical-cga-validations: <bad> unexpected failures"; returns the failure count
            %   and the struct array of run().
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            failures = nuga.validations.CanonicalCGaValidations().run(max(4, minDimensions + 2), min(14, maxDimensions + 2));
            for j = 1:numel(failures)
                fprintf('n=%d %s: %s\n', failures(j).N, failures(j).Check, failures(j).Error);
            end
            bad = numel(failures);
            fprintf('canonical-cga-validations: %d unexpected failures\n', bad);
        end
    end

    methods (Hidden)
        function runCheck(obj, entry, space, n)
            %RUNCHECK Call one CHECKS entry: (space, n - 2) for arity 1, (space, space, n - 2) for arity 2.
            if entry.Arity == 1
                obj.(entry.Name)(space, n - 2);
            else
                obj.(entry.Name)(space, space, n - 2);
            end
        end

        function printIfVerbose(obj, text)
            %PRINTIFVERBOSE Python _print: print text (an empty line without argument) when Verbose.
            if obj.Verbose
                if nargin < 2
                    fprintf('\n');
                else
                    fprintf('%s\n', text);
                end
            end
        end

        function p = randomPoint3(obj, scale)
            %RANDOMPOINT3 Python _v(next_double() * scale, next_double() * scale, next_double() * scale).
            x = obj.RandomGenerator.nextDouble() * scale;
            y = obj.RandomGenerator.nextDouble() * scale;
            z = obj.RandomGenerator.nextDouble() * scale;
            p = [x; y; z];
        end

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
    end

    methods (Static, Hidden)
    end
end
