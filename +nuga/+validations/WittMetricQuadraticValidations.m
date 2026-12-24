classdef WittMetricQuadraticValidations
    %WITTMETRICQUADRATICVALIDATIONS Cross-representation checks for pseudo-Euclidean signatures (p, q), q >= 1.
    %   Port of validations/witt_metric_quadratic_validations.py (C# Validations/
    %   WittMetricQuadraticValidations.cs). Two families:
    %   * metric (validateAllMetricSpaces): every operation on a nuga.WittQuadraticSpace object
    %     must equal the same operation on the diagonal-metric object produced by
    %     nuga.converters.WittMetricConverter, mapped back to Witt coordinates. Spaces
    %     Witt(e + n/2, n/2) for e in 1..maxDim-2, n even in 2..maxDim-e.
    %   * quadratic (validateAllQuadraticSpaces): the Witt object must equal the
    %     nuga.SylvesterQuadraticSpace object built from the same raw data. Same loops from e = 0.
    %   validateAll runs only the metric family, as C#. Every check runs TRIALS trials seeded with
    %   42 + n and uses the C# tolerance.
    %
    %   Differences from C# (as in NuGApy): every comparison is recorded and the run continues;
    %   errors carry the size of the compared values and a miss within tolerance relative to
    %   that size (Failure IsConditioning) is reported but does not fail the run; k-vector
    %   distances use Plucker coordinates; the random streams differ.
    %
    %   r = nuga.validations.WittMetricQuadraticValidations.validateAllMetricSpaces(6, @(s) []);
    %   bad = nuga.validations.WittMetricQuadraticValidations.runWittMetricQuadratic(8);
    %
    %   MATLAB mapping of the module's private classes (Hidden helper classes):
    %     _Rand   -> nuga.validations.WittMetricQuadraticRand (a CsRandom subclass)
    %     Error   -> nuga.validations.WittMetricQuadraticError (value class: Value, Scale; double(e)
    %                is the float value) - MATLAB cannot subclass double
    %     Failure -> nuga.validations.WittMetricQuadraticFailure (value class)
    %     Report  -> nuga.validations.WittMetricQuadraticReport (handle class)
    %   METRIC_VALIDATIONS / QUADRATIC_VALIDATIONS are cells of function handles; the space lists
    %   are struct arrays (Name, Converter) and (Name, WittSpace, QuadraticSpace); the private
    %   driver _run is the Hidden runConfigs (run is a MATLAB builtin). Python callers may set the
    %   module attribute TRIALS; MATLAB constants are read-only, so the checks read trialCount(),
    %   which returns TRIALS unless trialCount(k) set an override (trialCount([]) clears it).

    properties (Constant)
        TRIALS = 100    % trials per check
        METRIC_VALIDATIONS = { ...
            @nuga.validations.WittMetricQuadraticValidations.validateSpaceBinaryMetric, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSubspaceUnaryMetric, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSubspaceBinaryMetric, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSimilitudeUnaryMetric, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSimilitudeBinaryMetric, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSimilitudeMapMetric, ...
            @nuga.validations.WittMetricQuadraticValidations.validateBivectorUnaryMetric, ...
            @nuga.validations.WittMetricQuadraticValidations.validateBivectorBinaryMetric, ...
            @nuga.validations.WittMetricQuadraticValidations.validateBivectorMapMetric}
        QUADRATIC_VALIDATIONS = { ...
            @nuga.validations.WittMetricQuadraticValidations.validateSpaceUnaryQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSpaceBinaryQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSubspaceUnaryQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSubspaceBinaryQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSimilitudeUnaryQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSimilitudeBinaryQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateSimilitudeMapQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateBivectorUnaryQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateBivectorBinaryQuadratic, ...
            @nuga.validations.WittMetricQuadraticValidations.validateBivectorMapQuadratic}
    end

    % ================================================================== helpers
    methods (Static)
        function x = reflectionConditioning(similitude)
            %REFLECTIONCONDITIONING max over the reflection normals n of |n|^2 / |<n, n>_M| (1 for unit Euclidean normals).
            %   A similitude stored as a product of reflections with normals close to the null cone
            %   has a similarity matrix known only to about eps * conditioning relative accuracy.
            normals = double(similitude.ReflectionVectorsMatrix);
            x = 1.0;
            if isempty(normals)
                return;
            end
            space = similitude.BaseSpace;
            M = 'nuga.validations.WittMetricQuadraticValidations';
            for j = 1:size(normals, 2)
                n = normals(:, j);
                nn = abs(double(space.normSquared(n)));
                if nn > 0
                    value = (n.' * n) / nn;
                else
                    value = Inf;
                end
                x = feval([M '.pyMax'], x, value);
            end
        end

        function e = kvectorDistance(a, b)
            %KVECTORDISTANCE (a.ToVGaKVector() - b.ToVGaKVector()).Magnitude() through Plucker coordinates.
            %   Returns a nuga.validations.WittMetricQuadraticError; blades of different grades have
            %   disjoint support, so their distance is sqrt(|a|^2 + |b|^2).
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            [ga, pa] = M.kvector(a);
            [gb, pb] = M.kvector(b);
            if ga ~= gb
                e = nuga.validations.WittMetricQuadraticError(sqrt(pa.' * pa + pb.' * pb), ...
                    M.pyMax(M.fro(pa), M.fro(pb)));
                return;
            end
            e = M.dist(pa, pb);
        end

        function configs = getMetricSpaces(maxDim)
            %GETMETRICSPACES Struct array (Name, Converter): 'WittSpace (p, q)' and WittMetricConverter.witt(p, q).
            if nargin < 1 || isempty(maxDim), maxDim = 12; end
            configs = struct('Name', {}, 'Converter', {});
            for e = 1:(maxDim - 2)
                for n = 2:2:(maxDim - e)
                    p = e + n / 2;
                    q = n / 2;
                    configs(end + 1) = struct('Name', sprintf('WittSpace (%d, %d)', p, q), ...
                        'Converter', nuga.converters.WittMetricConverter.witt(p, q)); %#ok<AGROW>
                end
            end
        end

        function configs = getQuadraticSpaces(maxDim)
            %GETQUADRATICSPACES Struct array (Name, WittSpace, QuadraticSpace): Witt(p, q) and its Sylvester space.
            if nargin < 1 || isempty(maxDim), maxDim = 12; end
            configs = struct('Name', {}, 'WittSpace', {}, 'QuadraticSpace', {});
            for e = 0:(maxDim - 2)
                for n = 2:2:(maxDim - e)
                    p = e + n / 2;
                    q = n / 2;
                    ws = nuga.WittQuadraticSpace.witt(p, q);
                    configs(end + 1) = struct('Name', sprintf('WittSpace (%d, %d)', p, q), 'WittSpace', ws, ...
                        'QuadraticSpace', ws.toSylvesterSpace()); %#ok<AGROW>
                end
            end
        end
    end

    methods (Static, Hidden)
        function h = helpers()
            %HELPERS Struct of handles to the private module functions (M.dist(...) in the check bodies).
            persistent cache
            if isempty(cache)
                E = 'nuga.validations.WittMetricQuadraticValidations.';
                names = {'fro', 'dist', 'simDist', 'kvector', 'kvectorDistance', 'reflectionConditioning', ...
                    'randomSimilitude', 'twinSubspace', 'twinSimilitude', 'pyMax', 'trialCount'};
                cache = struct();
                for k = 1:numel(names)
                    cache.(names{k}) = str2func([E names{k}]);
                end
            end
            h = cache;
        end

        function n = trialCount(value)
            %TRIALCOUNT Trials per check: TRIALS, or the override set by trialCount(value) ([] clears it).
            %   MATLAB-only hook replacing the assignment of the Python module attribute TRIALS.
            persistent override
            if nargin >= 1
                override = value;
            end
            if isempty(override)
                n = nuga.validations.WittMetricQuadraticValidations.TRIALS;
            else
                n = double(override);
            end
        end

        function m = pyMax(a, b)
            %PYMAX Python max(a, b): b only when b > a (so a NaN first argument is kept).
            if b > a
                m = b;
            else
                m = a;
            end
        end

        function x = fro(m)
            %FRO Frobenius norm (2-norm of a vector, |x| of a scalar) (Python _fro).
            m = double(m);
            x = norm(m(:));
        end

        function e = dist(a, b)
            %DIST (a - b).FrobeniusNorm() / .L2Norm(), carrying max(1, |a|, |b|) as its scale (Python _dist).
            M = 'nuga.validations.WittMetricQuadraticValidations';
            a = double(a);
            b = double(b);
            if ~isequal(size(a), size(b)) && isvector(a) && isvector(b) && numel(a) == numel(b)
                d = a(:) - b(:);        % 1-D vectors in NumPy, whatever their MATLAB orientation
            else
                d = a - b;
            end
            fro = str2func([M '.fro']);
            e = nuga.validations.WittMetricQuadraticError(fro(d), ...
                nuga.validations.WittMetricQuadraticValidations.pyMax(fro(a), fro(b)));
        end

        function e = simDist(similitude, otherMatrix)
            %SIMDIST dist(similitude.getSimilarityMatrix(), otherMatrix) with scale |S| * reflectionConditioning.
            M = 'nuga.validations.WittMetricQuadraticValidations';
            d = feval([M '.dist'], similitude.getSimilarityMatrix(), otherMatrix);
            e = nuga.validations.WittMetricQuadraticError(d.Value, ...
                d.Scale * feval([M '.reflectionConditioning'], similitude));
        end

        function [grade, p] = kvector(subspace)
            %KVECTOR Grade and Plucker coordinates (weight * maximal minors) of a subspace (Python _kvector).
            basis = double(subspace.getBasisMatrix());
            grade = size(basis, 2);
            p = nuga.validations.CrossRepCommon.pluckerCoordinates(basis, double(subspace.Weight));
            p = p(:);
        end

        function s = randomSimilitude(space, rand, n)
            %RANDOMSIMILITUDE space.randomSimilitude(rng, GetInt32(1, n + 1), GetFloat64(0.1, 3.1)).
            count = rand.getInt32(1, n + 1);
            scale = rand.getFloat64(0.1, 3.1);
            s = space.randomSimilitude(rand.Generator, count, scale);
        end

        function s = twinSubspace(qs, sub)
            %TWINSUBSPACE The subspace of qs with the same basis and weight (taken as orthonormal).
            s = qs.subspace(sub.BasisMatrix, sub.Weight, true);
        end

        function s = twinSimilitude(qs, sim)
            %TWINSIMILITUDE The similitude of qs with the same normals and scale.
            s = qs.similitude(sim.ReflectionVectorsMatrix, sim.ScalingFactor);
        end
    end

    % ================================================================== metric (converter) checks
    methods (Static)
        function validateSpaceBinaryMetric(c, r)
            %VALIDATESPACEBINARYMETRIC Metric-weighted vectors / columns, Gram matrices, norms, inner products, distances.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            ds = c.BaseMetricSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                u1 = rand.realVector(n); u2 = c.wittToMetricVector(u1);
                v1 = rand.realVector(n); v2 = c.wittToMetricVector(v1);
                m1 = rand.realMatrix(n, rand.getInt32(1, n + 1)); m2 = c.wittToMetricColumnVectors(m1);
                r.check('Space: metric weighted vector', i, @() M.dist( ...
                    ws.getMetricWeightedVector(v1), c.metricToWittVector(ds.getMetricWeightedVector(v2))), 1e-10);
                r.check('Space: metric weighted columns', i, @() M.dist(ws.getMetricWeightedColumnVectors(m1), ...
                    c.metricToWittColumnVectors(ds.getMetricWeightedColumnVectors(m2))), 1e-10);
                r.check('Space: metric Gram matrix', i, @() M.dist( ...
                    ws.getMetricGramMatrix(m1), ds.getMetricGramMatrix(m2)), 1e-10);
                r.check('Space: norm squared', i, @() ws.normSquared(v1) - ds.normSquared(v2), 1e-10);
                r.check('Space: inner product', i, @() ws.innerProduct(u1, v1) - ds.innerProduct(u2, v2), 1e-10);
                r.check('Space: distance squared', i, @() ws.distanceSquared(u1, v1) - ds.distanceSquared(u2, v2), ...
                    1e-10);
            end
        end

        function validateSubspaceUnaryMetric(c, r)
            %VALIDATESUBSPACEUNARYMETRIC Round trip, Gram matrix, projection / reflection matrices, reciprocal subspace.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                sub1 = ws.randomSubspace(rand.getInt32(1, n + 1), rand.Generator);
                sub2 = c.wittToMetricSubspace(sub1);
                r.check('Subspace: round trip', i, @() M.kvectorDistance(sub1, c.metricToWittSubspace(sub2)), 1e-10);
                r.check('Subspace: metric Gram matrix', i, @() M.dist(sub1.MetricGramMatrix, sub2.MetricGramMatrix), ...
                    1e-10);
                r.check('Subspace: projection matrix', i, @() M.dist( ...
                    sub1.getProjectionMatrix(), c.metricToWittMatrix(sub2.getProjectionMatrix())), 1e-9);
                r.check('Subspace: reflection matrix', i, @() M.dist( ...
                    sub1.getReflectionMatrix(), c.metricToWittMatrix(sub2.getReflectionMatrix())), 1e-10);
                r.check('Subspace: reciprocal subspace', i, @() M.kvectorDistance( ...
                    sub1.getReciprocalSubspace(), c.metricToWittSubspace(sub2.getReciprocalSubspace())), 1e-9);
            end
        end

        function validateSubspaceBinaryMetric(c, r)
            %VALIDATESUBSPACEBINARYMETRIC Projections, reflections, contractions, outer product, cross Gram, hyperplanes.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            toW = @(s) c.metricToWittSubspace(s);
            for i = 0:(M.trialCount() - 1)
                v1 = rand.realVector(n); v2 = c.wittToMetricVector(v1);
                m1 = rand.realMatrix(n, rand.getInt32(1, n + 1)); m2 = c.wittToMetricColumnVectors(m1);
                sub1 = ws.randomSubspace(rand.getInt32(1, n + 1), rand.Generator); sub2 = c.wittToMetricSubspace(sub1);
                sub3 = ws.randomSubspace(rand.getInt32(1, n + 1), rand.Generator); sub4 = c.wittToMetricSubspace(sub3);
                r.check('Subspace: project vector', i, @() M.dist( ...
                    sub1.projectVector(v1), c.metricToWittVector(sub2.projectVector(v2))), 1e-10);
                r.check('Subspace: reflect vector', i, @() M.dist( ...
                    sub1.reflectVector(v1), c.metricToWittVector(sub2.reflectVector(v2))), 1e-10);
                r.check('Subspace: inverse projection of vector', i, @() M.kvectorDistance( ...
                    sub1.inverseProjectionOfVector(v1), toW(sub2.inverseProjectionOfVector(v2))), 1e-10);
                r.check('Subspace: reflect column vectors', i, @() M.dist( ...
                    sub1.reflectColumnVectors(m1), c.metricToWittColumnVectors(sub2.reflectColumnVectors(m2))), ...
                    1e-10);
                r.check('Subspace: project subspace', i, @() M.kvectorDistance( ...
                    sub1.projectSubspace(sub3), toW(sub2.projectSubspace(sub4))), 1e-10);
                r.check('Subspace: reject subspace', i, @() M.kvectorDistance( ...
                    sub1.rejectSubspace(sub3), toW(sub2.rejectSubspace(sub4))), 1e-10);
                r.check('Subspace: reflect subspace', i, @() M.kvectorDistance( ...
                    sub1.reflectSubspace(sub3), toW(sub2.reflectSubspace(sub4))), 1e-10);
                r.check('Subspace: left contraction', i, @() M.kvectorDistance( ...
                    sub1.leftContraction(sub3), toW(sub2.leftContraction(sub4))), 1e-10);
                r.check('Subspace: right contraction', i, @() M.kvectorDistance( ...
                    sub1.rightContraction(sub3), toW(sub2.rightContraction(sub4))), 1e-10);
                r.check('Subspace: outer product', i, @() M.kvectorDistance( ...
                    sub1.gaOp(sub3), toW(sub2.gaOp(sub4))), 1e-10);
                r.check('Subspace: cross Gram matrix', i, @() M.dist( ...
                    sub1.getCrossGramMatrix(sub3), sub2.getCrossGramMatrix(sub4)), 1e-10);
                r.check('Subspace: project on hyperplane', i, @() M.kvectorDistance( ...
                    sub1.projectOnHyperPlane(v1), toW(sub2.projectOnHyperPlane(v2))), 1e-10);
                r.check('Subspace: reflect in hyperplane', i, @() M.kvectorDistance( ...
                    sub1.reflectInHyperPlane(v1), toW(sub2.reflectInHyperPlane(v2))), 1e-10);
                r.check('Subspace: reflect in subspace', i, @() M.kvectorDistance( ...
                    sub1.reflectInSubspace(sub3), toW(sub2.reflectInSubspace(sub4))), 1e-10);
            end
        end

        function validateSimilitudeUnaryMetric(c, r)
            %VALIDATESIMILITUDEUNARYMETRIC Similarity / isometry matrices, inverse, logarithm of rotations.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            m2w = @(x) c.metricToWittMatrix(x);
            for i = 0:(M.trialCount() - 1)
                sim1 = M.randomSimilitude(ws, rand, n);
                sim2 = c.wittToMetricSimilitude(sim1);
                r.check('Similitude: similarity matrix', i, @() M.dist( ...
                    sim1.getSimilarityMatrix(), m2w(sim2.getSimilarityMatrix())), 1e-9);
                r.check('Similitude: isometry matrix', i, @() M.dist( ...
                    sim1.getIsometryMatrix(), m2w(sim2.getIsometryMatrix())), 1e-9);
                r.check('Similitude: inverse', i, @() M.dist( ...
                    sim1.getInverse().getSimilarityMatrix(), m2w(sim2.getInverse().getSimilarityMatrix())), 1e-9);
                if sim1.isRotation()
                    r.check('Similitude: logarithm', i, @() M.dist(sim1.getLogarithmMatrix(), ...
                        c.metricToWittBivectorCoefficients(sim2.getLogarithmMatrix())), 1e-10);
                end
            end
        end

        function validateSimilitudeBinaryMetric(c, r)
            %VALIDATESIMILITUDEBINARYMETRIC Reflections of similitudes in hyperplanes / subspaces, composition.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            m2w = @(x) c.metricToWittMatrix(x);
            for i = 0:(M.trialCount() - 1)
                v1 = rand.realVector(n); v2 = c.wittToMetricVector(v1);
                m1 = rand.orthogonalMatrix(n, rand.getInt32(1, n + 1));
                w = rand.getFloat64(-3, 3);
                sub1 = ws.subspace(m1, w, true); sub2 = c.wittToMetricSubspace(sub1);
                sim1 = M.randomSimilitude(ws, rand, n); sim2 = c.wittToMetricSimilitude(sim1);
                sim3 = M.randomSimilitude(ws, rand, n); sim4 = c.wittToMetricSimilitude(sim3);
                r.check('Similitude: reflect in hyperplane', i, @() M.simDist(sim1.reflectInHyperplane(v1), ...
                    m2w(sim2.reflectInHyperplane(v2).getSimilarityMatrix())), 1e-6);
                r.check('Similitude: reflect in subspace', i, @() M.simDist(sim1.reflectInSubspace(sub1), ...
                    m2w(sim2.reflectInSubspace(sub2).getSimilarityMatrix())), 1e-7);
                r.check('Similitude: compose', i, @() M.simDist(sim1.compose(sim3), ...
                    m2w(sim2.compose(sim4).getSimilarityMatrix())), 1e-7);
            end
        end

        function validateSimilitudeMapMetric(c, r)
            %VALIDATESIMILITUDEMAPMETRIC Images of vectors, columns, subspaces, bivectors and similitudes; reflections.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            m2w = @(x) c.metricToWittMatrix(x);
            for i = 0:(M.trialCount() - 1)
                v1 = rand.realVector(n); v2 = c.wittToMetricVector(v1);
                m1 = rand.realMatrix(n, 20); m2 = c.wittToMetricColumnVectors(m1);
                b = rand.skewMatrix(n);
                sim1 = M.randomSimilitude(ws, rand, n);
                sub1 = ws.randomSubspace(rand.getInt32(0, n + 1), rand.Generator);
                biv1 = ws.bivectorFromCoefficientsMatrix(b);
                mapped1 = M.randomSimilitude(ws, rand, n);
                sim2 = c.wittToMetricSimilitude(sim1);
                sub2 = c.wittToMetricSubspace(sub1);
                biv2 = c.wittToMetricBivector(biv1);
                mapped2 = c.wittToMetricSimilitude(mapped1);
                r.check('Similitude map: vector', i, @() M.dist( ...
                    sim1.mapVector(v1), c.metricToWittVector(sim2.mapVector(v2))), 1e-10);
                r.check('Similitude map: column vectors', i, @() M.dist( ...
                    sim1.mapColumnVectors(m1), c.metricToWittColumnVectors(sim2.mapColumnVectors(m2))), 1e-10);
                r.check('Similitude map: subspace', i, @() M.kvectorDistance( ...
                    sim1.mapSubspace(sub1), c.metricToWittSubspace(sim2.mapSubspace(sub2))), 1e-10);
                r.check('Similitude map: bivector', i, @() M.dist(sim1.mapBivector(biv1).CoefficientsMatrix, ...
                    c.metricToWittBivector(sim2.mapBivector(biv2)).CoefficientsMatrix), 1e-10);
                r.check('Similitude map: similitude', i, @() M.simDist(sim1.mapSimilitude(mapped1), ...
                    m2w(sim2.mapSimilitude(mapped2).getSimilarityMatrix())), 1e-7);
                r.check('Similitude map: reflect in hyperplane', i, @() M.simDist(sim1.reflectInHyperplane(v1), ...
                    m2w(sim2.reflectInHyperplane(v2).getSimilarityMatrix())), 1e-6);
                r.check('Similitude map: reflect in subspace', i, @() M.simDist(sim1.reflectInSubspace(sub1), ...
                    m2w(sim2.reflectInSubspace(sub2).getSimilarityMatrix())), 1e-6);
            end
        end

        function validateBivectorUnaryMetric(c, r)
            %VALIDATEBIVECTORUNARYMETRIC Norm, isometry generator, 2-form, exponential matrix and rotor.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            m2w = @(x) c.metricToWittMatrix(x);
            for i = 0:(M.trialCount() - 1)
                biv1 = ws.bivectorFromCoefficientsMatrix(rand.skewMatrix(n) * 0.05);
                biv2 = c.wittToMetricBivector(biv1);
                r.check('Bivector: norm squared', i, @() biv1.normSquared() - biv2.normSquared(), 1e-10);
                r.check('Bivector: isometry generator', i, @() M.dist( ...
                    biv1.getIsometryGeneratorMatrix(), m2w(biv2.getIsometryGeneratorMatrix())), 1e-10);
                r.check('Bivector: 2-form matrix', i, @() M.dist( ...
                    biv1.get2formMatrix(), m2w(biv2.get2formMatrix())), 1e-10);
                r.check('Bivector: exp as matrix', i, @() M.dist(biv1.expAsMatrix(), m2w(biv2.expAsMatrix())), 1e-10);
                r.check('Bivector: exp', i, @() M.dist( ...
                    biv1.exp().getIsometryMatrix(), m2w(biv2.exp().getIsometryMatrix())), 1e-10);
            end
        end

        function validateBivectorBinaryMetric(c, r)
            %VALIDATEBIVECTORBINARYMETRIC Inner product, commutator, matrix action and vector contractions.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            m2wv = @(x) c.metricToWittVector(x);
            for i = 0:(M.trialCount() - 1)
                v1 = rand.realVector(n); v2 = c.wittToMetricVector(v1);
                biv1 = ws.bivectorFromCoefficientsMatrix(rand.skewMatrix(n) * 0.05);
                biv2 = ws.bivectorFromCoefficientsMatrix(rand.skewMatrix(n) * 0.05);
                biv3 = c.wittToMetricBivector(biv1);
                biv4 = c.wittToMetricBivector(biv2);
                r.check('Bivector: inner product', i, @() biv1.innerProduct(biv2) - biv3.innerProduct(biv4), 1e-10);
                r.check('Bivector: commutator', i, @() M.dist(biv1.commutator(biv2).CoefficientsMatrix, ...
                    c.metricToWittBivector(biv3.commutator(biv4)).CoefficientsMatrix), 1e-10);
                r.check('Bivector: apply matrix', i, @() M.dist( ...
                    biv1.applyMatrix(v1), m2wv(biv3.applyMatrix(v2))), 1e-10);
                r.check('Bivector: left contraction with vector', i, @() M.dist( ...
                    biv1.leftContractionWithVector(v1), m2wv(biv3.leftContractionWithVector(v2))), 1e-10);
                r.check('Bivector: right contraction with vector', i, @() M.dist( ...
                    biv1.rightContractionWithVector(v1), m2wv(biv3.rightContractionWithVector(v2))), 1e-10);
            end
        end

        function validateBivectorMapMetric(c, r)
            %VALIDATEBIVECTORMAPMETRIC Bivectors mapped by a matrix and a similitude, reflected in a hyperplane / subspace.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = c.Dimensions;
            ws = c.BaseWittSpace;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            m2wb = @(x) c.metricToWittBivectorCoefficients(x);
            for i = 0:(M.trialCount() - 1)
                v1 = rand.realVector(n); v2 = c.wittToMetricVector(v1);
                bivMatrix = rand.skewMatrix(n) * 0.05;
                map1 = rand.realMatrix(n, n); map2 = c.wittToMetricMatrix(map1);
                biv1 = ws.bivectorFromCoefficientsMatrix(bivMatrix); biv2 = c.wittToMetricBivector(biv1);
                sim1 = M.randomSimilitude(ws, rand, n); sim2 = c.wittToMetricSimilitude(sim1);
                sub1 = ws.randomSubspace(rand.getInt32(0, n + 1), rand.Generator); sub2 = c.wittToMetricSubspace(sub1);
                r.check('Bivector map: matrix', i, @() M.dist( ...
                    biv1.mapUsing(map1).CoefficientsMatrix, m2wb(biv2.mapUsing(map2).CoefficientsMatrix)), 1e-10);
                r.check('Bivector map: similitude', i, @() M.dist( ...
                    biv1.mapUsing(sim1).CoefficientsMatrix, m2wb(biv2.mapUsing(sim2).CoefficientsMatrix)), 1e-8);
                r.check('Bivector map: reflect in hyperplane', i, @() M.dist( ...
                    biv1.reflectInHyperplane(v1).CoefficientsMatrix, ...
                    m2wb(biv2.reflectInHyperplane(v2).CoefficientsMatrix)), 1e-10);
                r.check('Bivector map: reflect in subspace', i, @() M.dist( ...
                    biv1.reflectInSubspace(sub1).CoefficientsMatrix, ...
                    m2wb(biv2.reflectInSubspace(sub2).CoefficientsMatrix)), 1e-10);
            end
        end
    end

    % ================================================================== quadratic (Witt vs Sylvester) checks
    methods (Static)
        function validateSpaceUnaryQuadratic(qs, ws, r)
            %VALIDATESPACEUNARYQUADRATIC Metric matrix and its inverse.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            r.check('Space: metric matrix', 0, @() M.dist(qs.MetricMatrix, ws.MetricMatrix), 1e-5);
            r.check('Space: metric matrix inverse', 0, @() M.dist(qs.MetricMatrixInverse, ws.MetricMatrixInverse), ...
                1e-5);
        end

        function validateSpaceBinaryQuadratic(qs, ws, r)
            %VALIDATESPACEBINARYQUADRATIC Metric-weighted vectors / columns, Gram matrices, norms, inner products, distances.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                u = rand.realVector(n); v = rand.realVector(n);
                m = rand.realMatrix(n, rand.getInt32(1, n + 1));
                r.check('Space: metric weighted vector', i, @() M.dist( ...
                    ws.getMetricWeightedVector(v), qs.getMetricWeightedVector(v)), 1e-5);
                r.check('Space: metric weighted columns', i, @() M.dist( ...
                    ws.getMetricWeightedColumnVectors(m), qs.getMetricWeightedColumnVectors(m)), 1e-5);
                r.check('Space: metric Gram matrix', i, @() M.dist( ...
                    ws.getMetricGramMatrix(m), qs.getMetricGramMatrix(m)), 1e-5);
                r.check('Space: norm squared', i, @() ws.normSquared(v) - qs.normSquared(v), 1e-5);
                r.check('Space: inner product', i, @() ws.innerProduct(u, v) - qs.innerProduct(u, v), 1e-5);
                r.check('Space: distance squared', i, @() ws.distanceSquared(u, v) - qs.distanceSquared(u, v), 1e-5);
            end
        end

        function validateSubspaceUnaryQuadratic(qs, ws, r)
            %VALIDATESUBSPACEUNARYQUADRATIC Weighted basis, Gram, projection / reflection matrices, reciprocal, complement.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                sub1 = ws.randomSubspace(rand.getInt32(1, n + 1), rand.Generator);
                sub2 = M.twinSubspace(qs, sub1);
                r.check('Subspace: weighted basis', i, @() M.dist( ...
                    sub1.getWeightedBasisMatrix(), sub2.getWeightedBasisMatrix()), 1e-5);
                r.check('Subspace: metric Gram matrix', i, @() M.dist(sub1.MetricGramMatrix, sub2.MetricGramMatrix), ...
                    1e-5);
                r.check('Subspace: projection matrix', i, @() M.dist( ...
                    sub1.getProjectionMatrix(), sub2.getProjectionMatrix()), 1e-5);
                r.check('Subspace: reflection matrix', i, @() M.dist( ...
                    sub1.getReflectionMatrix(), sub2.getReflectionMatrix()), 1e-5);
                r.check('Subspace: reciprocal subspace', i, @() M.kvectorDistance( ...
                    sub1.getReciprocalSubspace(), sub2.getReciprocalSubspace()), 1e-5);
                r.check('Subspace: complement', i, @() M.kvectorDistance(sub1.complement(), sub2.complement()), 1e-5);
            end
        end

        function validateSubspaceBinaryQuadratic(qs, ws, r)
            %VALIDATESUBSPACEBINARYQUADRATIC Projections, reflections, contractions, outer product, cross Gram, hyperplanes.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                m = rand.realMatrix(n, rand.getInt32(1, n + 1));
                sub1 = ws.randomSubspace(rand.getInt32(1, n + 1), rand.Generator); sub2 = M.twinSubspace(qs, sub1);
                sub3 = ws.randomSubspace(rand.getInt32(1, n + 1), rand.Generator); sub4 = M.twinSubspace(qs, sub3);
                r.check('Subspace: project vector', i, @() M.dist(sub1.projectVector(v), sub2.projectVector(v)), 1e-5);
                r.check('Subspace: reflect vector', i, @() M.dist(sub1.reflectVector(v), sub2.reflectVector(v)), 1e-5);
                r.check('Subspace: inverse projection of vector', i, @() M.kvectorDistance( ...
                    sub1.inverseProjectionOfVector(v), sub2.inverseProjectionOfVector(v)), 1e-5);
                r.check('Subspace: factor out projection of vector', i, @() M.kvectorDistance( ...
                    sub1.factorOutProjectionOfVector(v), sub2.factorOutProjectionOfVector(v)), 1e-5);
                r.check('Subspace: reflect column vectors', i, @() M.dist( ...
                    sub1.reflectColumnVectors(m), sub2.reflectColumnVectors(m)), 1e-5);
                r.check('Subspace: project subspace', i, @() M.kvectorDistance( ...
                    sub1.projectSubspace(sub3), sub2.projectSubspace(sub4)), 1e-5);
                r.check('Subspace: reject subspace', i, @() M.kvectorDistance( ...
                    sub1.rejectSubspace(sub3), sub2.rejectSubspace(sub4)), 1e-5);
                r.check('Subspace: reflect subspace', i, @() M.kvectorDistance( ...
                    sub1.reflectSubspace(sub3), sub2.reflectSubspace(sub4)), 1e-5);
                r.check('Subspace: left contraction', i, @() M.kvectorDistance( ...
                    sub1.leftContraction(sub3), sub2.leftContraction(sub4)), 1e-5);
                r.check('Subspace: right contraction', i, @() M.kvectorDistance( ...
                    sub1.rightContraction(sub3), sub2.rightContraction(sub4)), 1e-5);
                r.check('Subspace: outer product', i, @() M.kvectorDistance(sub1.gaOp(sub3), sub2.gaOp(sub4)), 1e-5);
                r.check('Subspace: cross Gram matrix', i, @() M.dist( ...
                    sub1.getCrossGramMatrix(sub3), sub2.getCrossGramMatrix(sub4)), 1e-5);
                r.check('Subspace: project on hyperplane', i, @() M.kvectorDistance( ...
                    sub1.projectOnHyperPlane(v), sub2.projectOnHyperPlane(v)), 1e-5);
                r.check('Subspace: reflect in hyperplane', i, @() M.kvectorDistance( ...
                    sub1.reflectInHyperPlane(v), sub2.reflectInHyperPlane(v)), 1e-5);
                r.check('Subspace: reflect in subspace', i, @() M.kvectorDistance( ...
                    sub1.reflectInSubspace(sub3), sub2.reflectInSubspace(sub4)), 1e-5);
            end
        end

        function validateSimilitudeUnaryQuadratic(qs, ws, r)
            %VALIDATESIMILITUDEUNARYQUADRATIC Similarity and isometry matrices, inverse.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                sim1 = M.randomSimilitude(ws, rand, n); sim2 = M.twinSimilitude(qs, sim1);
                r.check('Similitude: similarity matrix', i, @() M.dist( ...
                    sim1.getSimilarityMatrix(), sim2.getSimilarityMatrix()), 1e-5);
                r.check('Similitude: isometry matrix', i, @() M.dist( ...
                    sim1.getIsometryMatrix(), sim2.getIsometryMatrix()), 1e-5);
                r.check('Similitude: inverse', i, @() M.dist( ...
                    sim1.getInverse().getIsometryMatrix(), sim2.getInverse().getIsometryMatrix()), 1e-5);
            end
        end

        function validateSimilitudeBinaryQuadratic(qs, ws, r)
            %VALIDATESIMILITUDEBINARYQUADRATIC Composition (the other C# checks are commented out; their draws are kept).
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                rand.realVector(n);     % v (only used by checks commented out in C#)
                m = rand.orthogonalMatrix(n, rand.getInt32(1, n + 1));
                w = rand.getFloat64(-3, 3);
                ws.subspace(m, w, true); qs.subspace(m, w, true);
                sim1 = M.randomSimilitude(ws, rand, n); sim2 = M.twinSimilitude(qs, sim1);
                sim3 = M.randomSimilitude(ws, rand, n); sim4 = M.twinSimilitude(qs, sim3);
                r.check('Similitude: compose', i, @() M.simDist(sim1.compose(sim3), ...
                    sim2.compose(sim4).getSimilarityMatrix()), 1e-5);
            end
        end

        function validateSimilitudeMapQuadratic(qs, ws, r)
            %VALIDATESIMILITUDEMAPQUADRATIC Images of vectors, columns, subspaces and bivectors.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                m = rand.realMatrix(n, 20);
                b = rand.skewMatrix(n);
                sim1 = M.randomSimilitude(ws, rand, n);
                sub1 = ws.randomSubspace(rand.getInt32(0, n + 1), rand.Generator);
                biv1 = ws.bivectorFromCoefficientsMatrix(b);
                M.randomSimilitude(ws, rand, n);     % mappedSim1 (only used by a check commented out in C#)
                sim2 = M.twinSimilitude(qs, sim1);
                sub2 = M.twinSubspace(qs, sub1);
                biv2 = qs.bivectorFromCoefficientsMatrix(b);
                r.check('Similitude map: vector', i, @() M.dist(sim1.mapVector(v), sim2.mapVector(v)), 1e-5);
                r.check('Similitude map: column vectors', i, @() M.dist( ...
                    sim1.mapColumnVectors(m), sim2.mapColumnVectors(m)), 1e-5);
                r.check('Similitude map: subspace', i, @() M.kvectorDistance( ...
                    sim1.mapSubspace(sub1), sim2.mapSubspace(sub2)), 1e-4);
                r.check('Similitude map: bivector', i, @() M.dist( ...
                    sim1.mapBivector(biv1).CoefficientsMatrix, sim2.mapBivector(biv2).CoefficientsMatrix), 1e-4);
            end
        end

        function validateBivectorUnaryQuadratic(qs, ws, r)
            %VALIDATEBIVECTORUNARYQUADRATIC Norm, isometry generator and 2-form.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                b = rand.skewMatrix(n) * 0.05;
                biv1 = ws.bivectorFromCoefficientsMatrix(b); biv2 = qs.bivectorFromCoefficientsMatrix(b);
                r.check('Bivector: norm squared', i, @() biv1.normSquared() - biv2.normSquared(), 1e-5);
                r.check('Bivector: isometry generator', i, @() M.dist( ...
                    biv1.getIsometryGeneratorMatrix(), biv2.getIsometryGeneratorMatrix()), 1e-5);
                r.check('Bivector: 2-form matrix', i, @() M.dist(biv1.get2formMatrix(), biv2.get2formMatrix()), 1e-5);
            end
        end

        function validateBivectorBinaryQuadratic(qs, ws, r)
            %VALIDATEBIVECTORBINARYQUADRATIC Inner product, commutator, matrix action and vector contractions.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                b1 = rand.skewMatrix(n) * 0.05; b2 = rand.skewMatrix(n) * 0.05;
                biv1 = ws.bivectorFromCoefficientsMatrix(b1); biv2 = ws.bivectorFromCoefficientsMatrix(b2);
                biv3 = qs.bivectorFromCoefficientsMatrix(b1); biv4 = qs.bivectorFromCoefficientsMatrix(b2);
                r.check('Bivector: inner product', i, @() biv1.innerProduct(biv2) - biv3.innerProduct(biv4), 1e-5);
                r.check('Bivector: commutator', i, @() M.dist( ...
                    biv1.commutator(biv2).CoefficientsMatrix, biv3.commutator(biv4).CoefficientsMatrix), 1e-5);
                r.check('Bivector: apply matrix', i, @() M.dist(biv1.applyMatrix(v), biv3.applyMatrix(v)), 1e-5);
                r.check('Bivector: left contraction with vector', i, @() M.dist( ...
                    biv1.leftContractionWithVector(v), biv3.leftContractionWithVector(v)), 1e-5);
                r.check('Bivector: right contraction with vector', i, @() M.dist( ...
                    biv1.rightContractionWithVector(v), biv3.rightContractionWithVector(v)), 1e-5);
            end
        end

        function validateBivectorMapQuadratic(qs, ws, r)
            %VALIDATEBIVECTORMAPQUADRATIC Bivectors mapped by a matrix and a similitude, reflected in a hyperplane / subspace.
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            n = qs.Dimensions;
            rand = nuga.validations.WittMetricQuadraticRand(42 + n);
            for i = 0:(M.trialCount() - 1)
                v = rand.realVector(n);
                b = rand.skewMatrix(n) * 0.05;
                mapMatrix = rand.realMatrix(n, n);
                biv1 = ws.bivectorFromCoefficientsMatrix(b); biv2 = qs.bivectorFromCoefficientsMatrix(b);
                sim1 = M.randomSimilitude(ws, rand, n); sim2 = M.twinSimilitude(qs, sim1);
                sub1 = ws.randomSubspace(rand.getInt32(0, n + 1), rand.Generator); sub2 = M.twinSubspace(qs, sub1);
                r.check('Bivector map: matrix', i, @() M.dist( ...
                    biv1.mapUsing(mapMatrix).CoefficientsMatrix, biv2.mapUsing(mapMatrix).CoefficientsMatrix), 1e-5);
                r.check('Bivector map: similitude', i, @() M.dist( ...
                    biv1.mapUsing(sim1).CoefficientsMatrix, biv2.mapUsing(sim2).CoefficientsMatrix), 1e-5);
                r.check('Bivector map: reflect in hyperplane', i, @() M.dist( ...
                    biv1.reflectInHyperplane(v).CoefficientsMatrix, biv2.reflectInHyperplane(v).CoefficientsMatrix), ...
                    1e-5);
                r.check('Bivector map: reflect in subspace', i, @() M.dist( ...
                    biv1.reflectInSubspace(sub1).CoefficientsMatrix, biv2.reflectInSubspace(sub2).CoefficientsMatrix), ...
                    1e-5);
            end
        end
    end

    % ================================================================== drivers
    methods (Static)
        function total = validateAllMetricSpaces(maxDim, out, validations)
            %VALIDATEALLMETRICSPACES Run the metric checks on every space of getMetricSpaces(maxDim).
            %   validateAllMetricSpaces(maxDim = 12, out = print, validations = METRIC_VALIDATIONS):
            %   returns the merged nuga.validations.WittMetricQuadraticReport ('Witt MetricSpace').
            %   validations = [] means the default (Python None); {} runs no check.
            W = 'nuga.validations.WittMetricQuadraticValidations';
            if nargin < 1 || isempty(maxDim), maxDim = 12; end
            if nargin < 2, out = []; end
            if nargin < 3 || (isnumeric(validations) && isempty(validations))
                validations = nuga.validations.WittMetricQuadraticValidations.METRIC_VALIDATIONS;
            end
            spaces = feval([W '.getMetricSpaces'], maxDim);
            configs = struct('Name', {}, 'Dims', {}, 'Args', {});
            for k = 1:numel(spaces)
                configs(end + 1) = struct('Name', spaces(k).Name, 'Dims', spaces(k).Converter.Dimensions, ...
                    'Args', {{spaces(k).Converter}}); %#ok<AGROW>
            end
            total = feval([W '.runConfigs'], 'Witt MetricSpace', configs, ...
                @(r, converter) feval([W '.runEach'], validations, converter, r), out);
        end

        function total = validateAllQuadraticSpaces(maxDim, out, validations)
            %VALIDATEALLQUADRATICSPACES Run the quadratic (Witt vs Sylvester) checks on getQuadraticSpaces(maxDim).
            %   validateAllQuadraticSpaces(maxDim = 12, out = print, validations = QUADRATIC_VALIDATIONS):
            %   returns the merged report ('Witt Quadratic').
            W = 'nuga.validations.WittMetricQuadraticValidations';
            if nargin < 1 || isempty(maxDim), maxDim = 12; end
            if nargin < 2, out = []; end
            if nargin < 3 || (isnumeric(validations) && isempty(validations))
                validations = nuga.validations.WittMetricQuadraticValidations.QUADRATIC_VALIDATIONS;
            end
            spaces = feval([W '.getQuadraticSpaces'], maxDim);
            configs = struct('Name', {}, 'Dims', {}, 'Args', {});
            for k = 1:numel(spaces)
                configs(end + 1) = struct('Name', spaces(k).Name, 'Dims', spaces(k).QuadraticSpace.Dimensions, ...
                    'Args', {{spaces(k).WittSpace, spaces(k).QuadraticSpace}}); %#ok<AGROW>
            end
            total = feval([W '.runConfigs'], 'Witt Quadratic', configs, ...
                @(r, ws, qs) feval([W '.runEach'], validations, qs, ws, r), out);
        end

        function reports = validateAll(maxDim, includeQuadratic, raiseOnFailure, out)
            %VALIDATEALL ValidateAll: the metric family (and, optionally, the quadratic one C# comments out).
            %   reports = validateAll(maxDim = 12, includeQuadratic = false, raiseOnFailure = true,
            %   out = print): a cell of reports. Raises nuga:AssertionError at the end when any
            %   comparison failed unexpectedly or threw (unless raiseOnFailure is false).
            W = 'nuga.validations.WittMetricQuadraticValidations';
            if nargin < 1 || isempty(maxDim), maxDim = 12; end
            if nargin < 2 || isempty(includeQuadratic), includeQuadratic = false; end
            if nargin < 3 || isempty(raiseOnFailure), raiseOnFailure = true; end
            if nargin < 4, out = []; end
            reports = {feval([W '.validateAllMetricSpaces'], maxDim, out)};
            if includeQuadratic
                reports{end + 1} = feval([W '.validateAllQuadraticSpaces'], maxDim, out);
            end
            feval([W '.raiseOnFailures'], reports, raiseOnFailure);
        end

        function [bad, reports] = runWittMetricQuadratic(maxDimensions)
            %RUNWITTMETRICQUADRATIC The "witt-metric-quadratic" command-line suite (validations/__main__.py).
            %   runWittMetricQuadratic(maxDimensions = 8): the metric and the quadratic families;
            %   bad = unexpected failures + exceptions. Prints "witt-metric-quadratic: <bad>
            %   unexpected failures".
            if nargin < 1 || isempty(maxDimensions), maxDimensions = 8; end
            W = 'nuga.validations.WittMetricQuadraticValidations';
            reports = {feval([W '.validateAllMetricSpaces'], maxDimensions), ...
                feval([W '.validateAllQuadraticSpaces'], maxDimensions)};
            bad = 0;
            for k = 1:numel(reports)
                bad = bad + numel(reports{k}.UnexpectedFailures) + numel(reports{k}.Exceptions);
            end
            fprintf('witt-metric-quadratic: %d unexpected failures\n', bad);
        end
    end

    methods (Static, Hidden)
        function total = runConfigs(label, configs, runOne, out)
            %RUNCONFIGS Python _run: one report per configuration, merged into total, with progress lines.
            %   configs: struct array (Name, Dims, Args); runOne(report, args{:}); out: line sink
            %   ([] = print).
            if isempty(out)
                out = @(s) fprintf('%s\n', s);
            end
            total = nuga.validations.WittMetricQuadraticReport(label);
            out(sprintf('Starting %s validations...', label));
            for k = 1:numel(configs)
                name = configs(k).Name;
                out(sprintf('Validating %s space (dim=%d)', name, configs(k).Dims));
                r = nuga.validations.WittMetricQuadraticReport(name);
                args = configs(k).Args;
                runOne(r, args{:});
                total.merge(r);
                conditioning = numel(r.Failures) - numel(r.UnexpectedFailures);
                if conditioning
                    note = sprintf(' (%d absolute-tolerance misses within relative tolerance)', conditioning);
                else
                    note = '';
                end
                if r.Passed
                    out(sprintf('  %s validation passed.%s', name, note));
                else
                    bad = r.UnexpectedFailures;
                    text = sprintf('  %s validation FAILED: %d comparisons, %d exceptions%s', name, numel(bad), ...
                        numel(r.Exceptions), note);
                    if ~isempty(bad)
                        worst = nuga.validations.WittMetricQuadraticValidations.worstFailure(bad);
                        text = [text, '; worst ', worst.toString()]; %#ok<AGROW>
                    end
                    out(text);
                end
                out('');
            end
        end

        function worst = worstFailure(failures)
            %WORSTFAILURE Python max(bad, key=lambda f: (isnan(f.error), f.relative_error)) (first maximum).
            worst = failures{1};
            for k = 2:numel(failures)
                f = failures{k};
                a = [double(isnan(f.Error)), f.RelativeError];
                b = [double(isnan(worst.Error)), worst.RelativeError];
                if a(1) ~= b(1)
                    greater = a(1) > b(1);
                else
                    greater = a(2) > b(2);      % NaN compares false, as in Python
                end
                if greater
                    worst = f;
                end
            end
        end

        function runEach(validations, varargin)
            %RUNEACH Call every validation with the same arguments.
            for k = 1:numel(validations)
                validations{k}(varargin{:});
            end
        end

        function raiseOnFailures(reports, raiseOnFailure)
            %RAISEONFAILURES nuga:AssertionError "<n> failed comparisons, <m> exceptions; first: ..." when any.
            failures = {};
            exceptions = struct('Space', {}, 'Check', {}, 'Trial', {}, 'Message', {});
            for k = 1:numel(reports)
                failures = [failures, reports{k}.UnexpectedFailures]; %#ok<AGROW>
                exceptions = [exceptions, reports{k}.Exceptions]; %#ok<AGROW>
            end
            if raiseOnFailure && (~isempty(failures) || ~isempty(exceptions))
                if ~isempty(failures)
                    first = failures{1}.toString();
                else
                    e = exceptions(1);
                    first = sprintf('(''%s'', ''%s'', %d, ''%s'')', e.Space, e.Check, e.Trial, e.Message);
                end
                error('nuga:AssertionError', '%d failed comparisons, %d exceptions; first: %s', numel(failures), ...
                    numel(exceptions), first);
            end
        end
    end
end
