classdef EuclideanMetricQuadraticValidations
    %EUCLIDEANMETRICQUADRATICVALIDATIONS Canonical, Witt and Sylvester spaces against EuclideanQuadraticSpace.
    %   Port of validations/euclidean_metric_quadratic_validations.py (C# Validations/
    %   EuclideanMetricQuadraticValidations.cs). nuga.CanonicalQuadraticSpace ("metric" spaces),
    %   nuga.WittQuadraticSpace and nuga.SylvesterQuadraticSpace must give the same results as
    %   nuga.EuclideanQuadraticSpace for Euclidean signatures, dimensions 2..maxDim. Every check
    %   runs TRIALS trials seeded with 42 + n and uses the C# tolerance (DEFAULT_TOLERANCE,
    %   except the gap and geodesic distances for Canonical and Sylvester at 1e-7 and the
    %   bivector exp for Canonical and Sylvester at 1e-11: TOLERANCE_OVERRIDES).
    %
    %   The C# file has one overload per space type with identical bodies apart from those
    %   tolerances, so each check is written once and takes the space type's overrides.
    %   Reporting, Plucker-coordinate k-vector distances and the absolute-vs-relative
    %   classification of misses are shared with nuga.validations.WittMetricQuadraticValidations
    %   (whose trialCount() also sets the number of trials here).
    %
    %   reports = nuga.validations.EuclideanMetricQuadraticValidations.validateAll(6, false, @(s) []);
    %   bad = nuga.validations.EuclideanMetricQuadraticValidations.runEuclideanMetricQuadratic(8);
    %
    %   MATLAB mapping: TOLERANCE_OVERRIDES is a struct (Witt, Canonical, Sylvester) of
    %   containers.Map (check name -> tolerance); the private _Checker class is a function handle
    %   check(name, trial, value) made by the Hidden checker(report, overrides); ALL_VALIDATIONS
    %   is a cell of function handles; getSpaces returns a struct array (Name, Space).

    properties (Constant)
        DEFAULT_TOLERANCE = 1e-12
        TOLERANCE_OVERRIDES = struct( ...
            'Witt', containers.Map('KeyType', 'char', 'ValueType', 'double'), ...
            'Canonical', nuga.validations.EuclideanMetricQuadraticValidations.LOOSE, ...
            'Sylvester', nuga.validations.EuclideanMetricQuadraticValidations.LOOSE)
        ALL_VALIDATIONS = { ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateSpaceUnary, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateSpaceBinary, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateSubspaceUnary, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateSubspaceBinary, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateSimilitudeUnary, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateSimilitudeBinary, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateSimilitudeMap, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateBivectorUnary, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateBivectorBinary, ...
            @nuga.validations.EuclideanMetricQuadraticValidations.validateBivectorMap}
    end

    properties (Constant, Hidden)
        % Per-space-type tolerance overrides, by check name (C# overload differences) (Python _LOOSE).
        LOOSE = containers.Map({'Subspace: gap distance', 'Subspace: geodesic distance', 'Bivector: exp'}, ...
            [1e-7, 1e-7, 1e-11])
        % kind -> (space-list name, factory, report label) (Python _SPACE_TYPES)
        SPACE_TYPES = struct( ...
            'Canonical', struct('Name', 'Euclidean Metric Space', ...
                'Factory', @nuga.CanonicalQuadraticSpace.euclidean, 'Label', 'Euclidean MetricSpace'), ...
            'Witt', struct('Name', 'Euclidean WittSpace', ...
                'Factory', @nuga.WittQuadraticSpace.euclidean, 'Label', 'Euclidean WittSpace'), ...
            'Sylvester', struct('Name', 'Euclidean Quadratic Space', ...
                'Factory', @nuga.SylvesterQuadraticSpace.euclidean, 'Label', 'Euclidean Quadratic'))
    end

    % ================================================================== helpers
    methods (Static, Hidden)
        function check = checker(report, overrides)
            %CHECKER Python _Checker: check(name, trial, value) = report.check(name, trial, value, tolerance of name).
            check = @(name, trial, value) report.check(name, trial, value, ...
                nuga.validations.EuclideanMetricQuadraticValidations.toleranceOf(overrides, name));
        end

        function t = toleranceOf(overrides, name)
            %TOLERANCEOF overrides.get(name, DEFAULT_TOLERANCE).
            if isKey(overrides, name)
                t = overrides(name);
            else
                t = nuga.validations.EuclideanMetricQuadraticValidations.DEFAULT_TOLERANCE;
            end
        end

        function s = randomSimilitude(space, rand, n)
            %RANDOMSIMILITUDE space.randomSimilitude(rng, GetInt32(1, n + 1), GetFloat64(0.1, 3.1)).
            count = rand.getInt32(1, n + 1);
            scale = rand.getFloat64(0.1, 3.1);
            s = space.randomSimilitude(rand.Generator, count, scale);
        end

        function s = twinSubspace(space, sub)
            %TWINSUBSPACE The subspace of space with the same basis and weight (taken as orthonormal).
            s = space.subspace(sub.BasisMatrix, sub.Weight, true);
        end

        function s = twinSimilitude(space, sim)
            %TWINSIMILITUDE The similitude of space with the same normals and scale.
            s = space.similitude(sim.ReflectionVectorsMatrix, sim.ScalingFactor);
        end
    end

    % ================================================================== checks (space = Canonical / Witt / Sylvester, es = Euclidean)
    methods (Static)
        function validateSpaceUnary(space, es, check)
            %VALIDATESPACEUNARY Metric matrix and its inverse.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            check('Space: metric matrix', 0, @() M.dist(space.MetricMatrix, es.MetricMatrix));
            check('Space: metric matrix inverse', 0, @() M.dist(space.MetricMatrixInverse, es.MetricMatrixInverse));
        end

        function validateSpaceBinary(space, es, check)
            %VALIDATESPACEBINARY Metric-weighted vectors / columns, Gram matrices, norms, inner products, distances.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                u = rand.realVector(n); v = rand.realVector(n);
                m = rand.realMatrix(n, rand.getInt32(1, n + 1));
                check('Space: metric weighted vector', i, @() M.dist( ...
                    es.getMetricWeightedVector(v), space.getMetricWeightedVector(v)));
                check('Space: metric weighted columns', i, @() M.dist( ...
                    es.getMetricWeightedColumnVectors(m), space.getMetricWeightedColumnVectors(m)));
                check('Space: metric Gram matrix', i, @() M.dist(es.getMetricGramMatrix(m), ...
                    space.getMetricGramMatrix(m)));
                check('Space: norm squared', i, @() es.normSquared(v) - space.normSquared(v));
                check('Space: inner product', i, @() es.innerProduct(u, v) - space.innerProduct(u, v));
                check('Space: distance squared', i, @() es.distanceSquared(u, v) - space.distanceSquared(u, v));
            end
        end

        function validateSubspaceUnary(space, es, check)
            %VALIDATESUBSPACEUNARY Weighted basis, Gram, projection / reflection matrices, reciprocal, complement.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                sub1 = es.randomSubspace(rand.getInt32(1, n + 1), rand.Generator);
                sub2 = feval([E '.twinSubspace'], space, sub1);
                check('Subspace: weighted basis', i, @() M.dist(sub1.getWeightedBasisMatrix(), ...
                    sub2.getWeightedBasisMatrix()));
                check('Subspace: metric Gram matrix', i, @() M.dist(sub1.MetricGramMatrix, sub2.MetricGramMatrix));
                check('Subspace: projection matrix', i, @() M.dist(sub1.getProjectionMatrix(), ...
                    sub2.getProjectionMatrix()));
                check('Subspace: reflection matrix', i, @() M.dist(sub1.getReflectionMatrix(), ...
                    sub2.getReflectionMatrix()));
                check('Subspace: reciprocal subspace', i, @() M.kvectorDistance( ...
                    sub1.getReciprocalSubspace(), sub2.getReciprocalSubspace()));
                check('Subspace: complement', i, @() M.kvectorDistance(sub1.complement(), sub2.complement()));
            end
        end

        function validateSubspaceBinary(space, es, check)
            %VALIDATESUBSPACEBINARY Projections, reflections, contractions, outer product, cross Gram, hyperplanes, distances.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                m = rand.realMatrix(n, rand.getInt32(1, n + 1));
                sub1 = es.randomSubspace(rand.getInt32(1, n + 1), rand.Generator);
                sub2 = feval([E '.twinSubspace'], space, sub1);
                sub3 = es.randomSubspace(rand.getInt32(1, n + 1), rand.Generator);
                sub4 = feval([E '.twinSubspace'], space, sub3);
                check('Subspace: project vector', i, @() M.dist(sub1.projectVector(v), sub2.projectVector(v)));
                check('Subspace: reflect vector', i, @() M.dist(sub1.reflectVector(v), sub2.reflectVector(v)));
                check('Subspace: inverse projection of vector', i, @() M.kvectorDistance( ...
                    sub1.inverseProjectionOfVector(v), sub2.inverseProjectionOfVector(v)));
                check('Subspace: factor out projection of vector', i, @() M.kvectorDistance( ...
                    sub1.factorOutProjectionOfVector(v), sub2.factorOutProjectionOfVector(v)));
                check('Subspace: reflect column vectors', i, @() M.dist(sub1.reflectColumnVectors(m), ...
                    sub2.reflectColumnVectors(m)));
                check('Subspace: project subspace', i, @() M.kvectorDistance( ...
                    sub1.projectSubspace(sub3), sub2.projectSubspace(sub4)));
                check('Subspace: reject subspace', i, @() M.kvectorDistance( ...
                    sub1.rejectSubspace(sub3), sub2.rejectSubspace(sub4)));
                check('Subspace: reflect subspace', i, @() M.kvectorDistance( ...
                    sub1.reflectSubspace(sub3), sub2.reflectSubspace(sub4)));
                check('Subspace: left contraction', i, @() M.kvectorDistance( ...
                    sub1.leftContraction(sub3), sub2.leftContraction(sub4)));
                check('Subspace: right contraction', i, @() M.kvectorDistance( ...
                    sub1.rightContraction(sub3), sub2.rightContraction(sub4)));
                check('Subspace: outer product', i, @() M.kvectorDistance(sub1.gaOp(sub3), sub2.gaOp(sub4)));
                check('Subspace: cross Gram matrix', i, @() M.dist(sub1.getCrossGramMatrix(sub3), ...
                    sub2.getCrossGramMatrix(sub4)));
                check('Subspace: project on hyperplane', i, @() M.kvectorDistance( ...
                    sub1.projectOnHyperPlane(v), sub2.projectOnHyperPlane(v)));
                check('Subspace: reflect in hyperplane', i, @() M.kvectorDistance( ...
                    sub1.reflectInHyperPlane(v), sub2.reflectInHyperPlane(v)));
                check('Subspace: reflect in subspace', i, @() M.kvectorDistance( ...
                    sub1.reflectInSubspace(sub3), sub2.reflectInSubspace(sub4)));
                check('Subspace: gap distance', i, @() sub1.getGapDistance(sub3) - sub2.getGapDistance(sub4));
                check('Subspace: geodesic distance', i, @() sub1.getGeodesicDistance(sub3) ...
                    - sub2.getGeodesicDistance(sub4));
            end
        end

        function validateSimilitudeUnary(space, es, check)
            %VALIDATESIMILITUDEUNARY Similarity / isometry matrices, inverse, logarithm of proper rotations.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                sim1 = feval([E '.randomSimilitude'], es, rand, n);
                sim2 = feval([E '.twinSimilitude'], space, sim1);
                check('Similitude: similarity matrix', i, @() M.dist(sim1.getSimilarityMatrix(), ...
                    sim2.getSimilarityMatrix()));
                check('Similitude: isometry matrix', i, @() M.dist(sim1.getIsometryMatrix(), ...
                    sim2.getIsometryMatrix()));
                check('Similitude: inverse', i, @() M.dist(sim1.getInverse().getIsometryMatrix(), ...
                    sim2.getInverse().getIsometryMatrix()));
                if sim1.IsProperRotation
                    check('Similitude: logarithm', i, @() M.dist(sim1.getLogarithmMatrix(), ...
                        sim2.getLogarithmMatrix()));
                end
            end
        end

        function validateSimilitudeBinary(space, es, check)
            %VALIDATESIMILITUDEBINARY Reflections of similitudes in hyperplanes / subspaces, composition.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                m = rand.orthogonalMatrix(n, rand.getInt32(1, n + 1));
                w = rand.getFloat64(-3, 3);
                sub1 = es.subspace(m, w, true); sub2 = space.subspace(m, w, true);
                sim1 = feval([E '.randomSimilitude'], es, rand, n); sim2 = feval([E '.twinSimilitude'], space, sim1);
                sim3 = feval([E '.randomSimilitude'], es, rand, n); sim4 = feval([E '.twinSimilitude'], space, sim3);
                check('Similitude: reflect in hyperplane', i, @() M.dist( ...
                    sim1.reflectInHyperplane(v).getSimilarityMatrix(), sim2.reflectInHyperplane(v).getSimilarityMatrix()));
                check('Similitude: reflect in subspace', i, @() M.dist( ...
                    sim1.reflectInSubspace(sub1).getSimilarityMatrix(), ...
                    sim2.reflectInSubspace(sub2).getSimilarityMatrix()));
                check('Similitude: compose', i, @() M.dist(sim1.compose(sim3).getSimilarityMatrix(), ...
                    sim2.compose(sim4).getSimilarityMatrix()));
            end
        end

        function validateSimilitudeMap(space, es, check)
            %VALIDATESIMILITUDEMAP Images of vectors, columns, subspaces, bivectors and similitudes; reflections.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                m = rand.realMatrix(n, 20);
                b = rand.skewMatrix(n);
                sim1 = feval([E '.randomSimilitude'], es, rand, n);
                sub1 = es.randomSubspace(rand.getInt32(0, n + 1), rand.Generator);
                biv1 = es.bivectorFromCoefficientsMatrix(b);
                mapped1 = feval([E '.randomSimilitude'], es, rand, n);
                sim2 = feval([E '.twinSimilitude'], space, sim1);
                sub2 = feval([E '.twinSubspace'], space, sub1);
                biv2 = space.bivectorFromCoefficientsMatrix(b);
                mapped2 = feval([E '.twinSimilitude'], space, mapped1);
                check('Similitude map: vector', i, @() M.dist(sim1.mapVector(v), sim2.mapVector(v)));
                check('Similitude map: column vectors', i, @() M.dist(sim1.mapColumnVectors(m), ...
                    sim2.mapColumnVectors(m)));
                check('Similitude map: subspace', i, @() M.dist(sim1.mapSubspace(sub1).getWeightedBasisMatrix(), ...
                    sim2.mapSubspace(sub2).getWeightedBasisMatrix()));
                check('Similitude map: bivector', i, @() M.dist(sim1.mapBivector(biv1).CoefficientsMatrix, ...
                    sim2.mapBivector(biv2).CoefficientsMatrix));
                check('Similitude map: similitude', i, @() M.dist( ...
                    sim1.mapSimilitude(mapped1).getSimilarityMatrix(), sim2.mapSimilitude(mapped2).getSimilarityMatrix()));
                check('Similitude map: reflect in hyperplane', i, @() M.dist( ...
                    sim1.reflectInHyperplane(v).getSimilarityMatrix(), sim2.reflectInHyperplane(v).getSimilarityMatrix()));
                check('Similitude map: reflect in subspace', i, @() M.dist( ...
                    sim1.reflectInSubspace(sub1).getSimilarityMatrix(), ...
                    sim2.reflectInSubspace(sub2).getSimilarityMatrix()));
            end
        end

        function validateBivectorUnary(space, es, check)
            %VALIDATEBIVECTORUNARY Norm, isometry generator, 2-form, exponential matrix and rotor.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                b = rand.skewMatrix(n) * 0.05;
                biv1 = es.bivectorFromCoefficientsMatrix(b); biv2 = space.bivectorFromCoefficientsMatrix(b);
                check('Bivector: norm squared', i, @() biv1.normSquared() - biv2.normSquared());
                check('Bivector: isometry generator', i, @() M.dist(biv1.getIsometryGeneratorMatrix(), ...
                    biv2.getIsometryGeneratorMatrix()));
                check('Bivector: 2-form matrix', i, @() M.dist(biv1.get2formMatrix(), biv2.get2formMatrix()));
                check('Bivector: exp as matrix', i, @() M.dist(biv1.expAsMatrix(), biv2.expAsMatrix()));
                check('Bivector: exp', i, @() M.dist(biv1.exp().getIsometryMatrix(), biv2.exp().getIsometryMatrix()));
            end
        end

        function validateBivectorBinary(space, es, check)
            %VALIDATEBIVECTORBINARY Inner product, metric distance, commutator, matrix action, vector contractions.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                b1 = rand.skewMatrix(n) * 0.05; b2 = rand.skewMatrix(n) * 0.05;
                biv1 = es.bivectorFromCoefficientsMatrix(b1); biv2 = es.bivectorFromCoefficientsMatrix(b2);
                biv3 = space.bivectorFromCoefficientsMatrix(b1); biv4 = space.bivectorFromCoefficientsMatrix(b2);
                check('Bivector: inner product', i, @() biv1.innerProduct(biv2) - biv3.innerProduct(biv4));
                check('Bivector: metric distance', i, @() biv1.metricDistanceTo(biv2) - biv3.metricDistanceTo(biv4));
                check('Bivector: commutator', i, @() M.dist(biv1.commutator(biv2).CoefficientsMatrix, ...
                    biv3.commutator(biv4).CoefficientsMatrix));
                check('Bivector: apply matrix', i, @() M.dist(biv1.applyMatrix(v), biv3.applyMatrix(v)));
                check('Bivector: left contraction with vector', i, @() M.dist( ...
                    biv1.leftContractionWithVector(v), biv3.leftContractionWithVector(v)));
                check('Bivector: right contraction with vector', i, @() M.dist( ...
                    biv1.rightContractionWithVector(v), biv3.rightContractionWithVector(v)));
            end
        end

        function validateBivectorMap(space, es, check)
            %VALIDATEBIVECTORMAP Bivectors mapped by a matrix and a similitude, reflected in a hyperplane / subspace.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            n = space.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                b = rand.skewMatrix(n) * 0.05;
                mapMatrix = rand.realMatrix(n, n);
                biv1 = es.bivectorFromCoefficientsMatrix(b); biv2 = space.bivectorFromCoefficientsMatrix(b);
                sim1 = feval([E '.randomSimilitude'], es, rand, n); sim2 = feval([E '.twinSimilitude'], space, sim1);
                sub1 = es.randomSubspace(rand.getInt32(0, n + 1), rand.Generator);
                sub2 = feval([E '.twinSubspace'], space, sub1);
                check('Bivector map: matrix', i, @() M.dist(biv1.mapUsing(mapMatrix).CoefficientsMatrix, ...
                    biv2.mapUsing(mapMatrix).CoefficientsMatrix));
                check('Bivector map: similitude', i, @() M.dist(biv1.mapUsing(sim1).CoefficientsMatrix, ...
                    biv2.mapUsing(sim2).CoefficientsMatrix));
                check('Bivector map: reflect in hyperplane', i, @() M.dist( ...
                    biv1.reflectInHyperplane(v).CoefficientsMatrix, biv2.reflectInHyperplane(v).CoefficientsMatrix));
                check('Bivector map: reflect in subspace', i, @() M.dist( ...
                    biv1.reflectInSubspace(sub1).CoefficientsMatrix, biv2.reflectInSubspace(sub2).CoefficientsMatrix));
            end
        end
    end

    % ================================================================== drivers
    methods (Static)
        function configs = getSpaces(kind, maxDim)
            %GETSPACES Struct array (Name, Space) of the kind's Euclidean spaces of dimensions 2..maxDim.
            %   kind: 'Canonical', 'Witt' or 'Sylvester'.
            if nargin < 2 || isempty(maxDim), maxDim = 12; end
            types = nuga.validations.EuclideanMetricQuadraticValidations.SPACE_TYPES;
            if ~isfield(types, kind)
                error('nuga:KeyError', '''%s''', kind);
            end
            t = types.(kind);
            configs = struct('Name', {}, 'Space', {});
            for n = 2:maxDim
                configs(end + 1) = struct('Name', t.Name, 'Space', t.Factory(n)); %#ok<AGROW>
            end
        end

        function r = validateAllMetricSpaces(maxDim, out, validations)
            %VALIDATEALLMETRICSPACES Canonical ("metric") spaces: validateAllMetricSpaces(maxDim = 12, out = print, validations = ALL_VALIDATIONS).
            if nargin < 1, maxDim = []; end
            if nargin < 2, out = []; end
            if nargin < 3, validations = []; end
            r = nuga.validations.EuclideanMetricQuadraticValidations.validateKind('Canonical', maxDim, out, validations);
        end

        function r = validateAllWittSpaces(maxDim, out, validations)
            %VALIDATEALLWITTSPACES Witt spaces: validateAllWittSpaces(maxDim = 12, out = print, validations = ALL_VALIDATIONS).
            if nargin < 1, maxDim = []; end
            if nargin < 2, out = []; end
            if nargin < 3, validations = []; end
            r = nuga.validations.EuclideanMetricQuadraticValidations.validateKind('Witt', maxDim, out, validations);
        end

        function r = validateAllQuadraticSpaces(maxDim, out, validations)
            %VALIDATEALLQUADRATICSPACES Sylvester spaces: validateAllQuadraticSpaces(maxDim = 12, out = print, validations = ALL_VALIDATIONS).
            if nargin < 1, maxDim = []; end
            if nargin < 2, out = []; end
            if nargin < 3, validations = []; end
            r = nuga.validations.EuclideanMetricQuadraticValidations.validateKind('Sylvester', maxDim, out, validations);
        end

        function reports = validateAll(maxDim, raiseOnFailure, out)
            %VALIDATEALL ValidateAll: metric (Canonical), Witt and quadratic (Sylvester) spaces, in that order.
            %   reports = validateAll(maxDim = 12, raiseOnFailure = true, out = print): a cell of three
            %   reports; raises nuga:AssertionError when any comparison failed unexpectedly or threw
            %   (unless raiseOnFailure is false).
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            if nargin < 1, maxDim = []; end
            if nargin < 2 || isempty(raiseOnFailure), raiseOnFailure = true; end
            if nargin < 3, out = []; end
            reports = {feval([E '.validateAllMetricSpaces'], maxDim, out), ...
                feval([E '.validateAllWittSpaces'], maxDim, out), ...
                feval([E '.validateAllQuadraticSpaces'], maxDim, out)};
            nuga.validations.WittMetricQuadraticValidations.raiseOnFailures(reports, raiseOnFailure);
        end

        function [bad, reports] = runEuclideanMetricQuadratic(maxDimensions)
            %RUNEUCLIDEANMETRICQUADRATIC The "euclidean-metric-quadratic" command-line suite (validations/__main__.py).
            %   runEuclideanMetricQuadratic(maxDimensions = 8): validateAll(max, raiseOnFailure =
            %   false); bad = unexpected failures + exceptions. Prints "euclidean-metric-quadratic:
            %   <bad> unexpected failures".
            if nargin < 1 || isempty(maxDimensions), maxDimensions = 8; end
            reports = nuga.validations.EuclideanMetricQuadraticValidations.validateAll(maxDimensions, false);
            bad = 0;
            for k = 1:numel(reports)
                bad = bad + numel(reports{k}.UnexpectedFailures) + numel(reports{k}.Exceptions);
            end
            fprintf('euclidean-metric-quadratic: %d unexpected failures\n', bad);
        end
    end

    methods (Static, Hidden)
        function total = validateKind(kind, maxDim, out, validations)
            %VALIDATEKIND Run the validations on getSpaces(kind, maxDim) against EuclideanQuadraticSpace (Python _validate_kind).
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            if isempty(maxDim), maxDim = 12; end
            if isnumeric(validations) && isempty(validations)
                validations = nuga.validations.EuclideanMetricQuadraticValidations.ALL_VALIDATIONS;
            end
            overrides = nuga.validations.EuclideanMetricQuadraticValidations.TOLERANCE_OVERRIDES.(kind);
            spaces = feval([E '.getSpaces'], kind, maxDim);
            configs = struct('Name', {}, 'Dims', {}, 'Args', {});
            for k = 1:numel(spaces)
                configs(end + 1) = struct('Name', sprintf('%s (n=%d)', spaces(k).Name, spaces(k).Space.Dimensions), ...
                    'Dims', spaces(k).Space.Dimensions, 'Args', {{spaces(k).Space}}); %#ok<AGROW>
            end
            label = nuga.validations.EuclideanMetricQuadraticValidations.SPACE_TYPES.(kind).Label;
            total = nuga.validations.WittMetricQuadraticValidations.runConfigs(label, configs, ...
                @(r, space) feval([E '.runOne'], r, space, overrides, validations), out);
        end

        function runOne(r, space, overrides, validations)
            %RUNONE All validations of one space against EuclideanQuadraticSpace.euclidean(n, space.Tolerances).
            es = nuga.EuclideanQuadraticSpace.euclidean(space.Dimensions, space.Tolerances);
            check = nuga.validations.EuclideanMetricQuadraticValidations.checker(r, overrides);
            for k = 1:numel(validations)
                validations{k}(space, es, check);
            end
        end
    end
end
