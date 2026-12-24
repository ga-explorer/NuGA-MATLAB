classdef SpacesAccuracyEvaluator < nuga.validations.AccuracyEvaluatorBase
    %SPACESACCURACYEVALUATOR Oracle accuracy evaluator for the shared space API (port of validations/spaces_oracle.py).
    %   Port of Spaces/SpacesAccuracyEvaluator.cs. WittQuadraticSpace, SylvesterQuadraticSpace
    %   and CanonicalQuadraticSpace are contestants on equal terms; EuclideanQuadraticSpace
    %   joins them for the Euclidean metric only. Each contestant is scored against a
    %   double-double oracle (vpa, nuga.validations.DD) that evaluates the defining formula of
    %   every operation. Each trial defines its exact problem in a home frame that alternates
    %   between Witt and canonical coordinates; every contestant receives the problem rounded
    %   once into its own coordinates. Strata: generic, near-threshold and wide-range inputs.
    %
    %   Needs the Symbolic Math Toolbox (the oracle); the nuga library never does.
    %
    %   e = nuga.validations.SpacesAccuracyEvaluator(wittSpace, spaceName = '', trials = 200, seed = 42)
    %   e.run()                     % prints the startup notes and the report through e.Out
    %   e.failures()                % struct array (Operation, Contestant, Summary)
    %   e.replayTrial(name, trial)  % trial is 0-based, as in the report
    %   evaluators = nuga.validations.SpacesAccuracyEvaluator.runFullBenchmarks(trials, seed, minDim, maxDim)
    %   bad = nuga.validations.SpacesAccuracyEvaluator.cli('Trials', 50, 'Min', 2, 'Max', 6)
    %
    %   Problem fields (ProblemRecord, Python names in parentheses): Stratum, U, V, Nullish,
    %   Columns, FrameA (frame_a), FrameB, FrameWeights, SubA, SubB, SubWeights, Coefficients,
    %   Generator, Rotor, Reflections, ReflectionCount, Dense, TestIsometry, TestSkew, TestBasis,
    %   TestBasisStrict, TestEuclideanBasis, Similarity, Orthogonal, Scale, Weight, Plucker,
    %   PluckerGrade, EuclideanNormal, PlaneU, PlaneV, SimpleBivector, Seed, Index, Index2,
    %   RandomGrade, RandomReflections. Index and Index2 are 1-based (Python draws 0-based
    %   indices: MATLAB stores index + 1); trial, stratum and home codes stay 0-based.
    %
    %   Ported differently: the cached eigen-structures Python attaches to ProblemRecord as
    %   properties (eigen_reflections, eigen_dense, eigen_rotor, built by _eigen_property) are
    %   the Static Hidden functions eigenReflections(p), eigenDense(p) and eigenRotor(p) (the
    %   same ProblemRecord.cached keys); operation Covers hold the MATLAB member names; the
    %   "BivectorSubspace (arrays)" row passes row vectors where Python passes lists.

    properties (Constant)
        STRATA = {'generic', 'near-threshold', 'wide-range'}
        GENERIC_NORM_RATIO = 0.1
    end

    properties (Constant, Hidden)
        KINDS = struct('Stratum', 'fixed', 'U', 'columns', 'V', 'columns', 'Nullish', 'columns', ...
            'Columns', 'columns', 'FrameA', 'columns', 'FrameB', 'columns', 'FrameWeights', 'fixed', ...
            'SubA', 'columns', 'SubB', 'columns', 'SubWeights', 'fixed', 'Coefficients', 'skew', ...
            'Generator', 'map', 'Rotor', 'map', 'Reflections', 'map', 'ReflectionCount', 'fixed', ...
            'Dense', 'map', 'TestIsometry', 'map', 'TestSkew', 'map', 'TestBasis', 'columns', ...
            'TestBasisStrict', 'fixed', 'TestEuclideanBasis', 'columns', 'Similarity', 'map', ...
            'Orthogonal', 'map', 'Scale', 'scalar', 'Weight', 'scalar', 'Plucker', 'plucker', ...
            'PluckerGrade', 'fixed', 'EuclideanNormal', 'columns', 'PlaneU', 'columns', 'PlaneV', 'columns', ...
            'SimpleBivector', 'skew', 'Seed', 'fixed', 'Index', 'fixed', 'Index2', 'fixed', ...
            'RandomGrade', 'fixed', 'RandomReflections', 'fixed')     % Python _KINDS
        VECTORS = {'U', 'V', 'Nullish', 'EuclideanNormal', 'PlaneU', 'PlaneV'}   % Python _VECTORS
    end

    properties (SetAccess = protected)
        WittSpace
        CanonicalSpace
        SylvesterSpace
        EuclideanSpace = []     % [] unless the signature is Euclidean
        WittFrame
        CanonicalFrame
        StartupNotes = {}
    end

    properties (Dependent)
        HasPositive
        IsIndefinite
        IsEuclideanSignature
    end

    properties (Hidden, SetAccess = protected)
        CanonicalDiagonal       % diagonal of the canonical metric (Python _canonical_diagonal), a column
        Tol                     % nuga.validations.SpaceTolerances (Python _tol)
        ContestantList = {}
        CatalogList = {}
    end

    methods (Static)
        function configs = getSpaces(minDim, maxDim)
            %GETSPACES The oracle configuration list (OracleCommon.getWittConfigurations).
            configs = nuga.validations.OracleCommon.getWittConfigurations(minDim, maxDim);
        end

        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions, csvPath, out)
            %RUNFULLBENCHMARKS Run every configuration of getSpaces(minDimensions, maxDimensions).
            %   runFullBenchmarks(trials = 200, seed = 42, minDimensions = 2, maxDimensions = 7,
            %   csvPath = [], out = print): builds each evaluator, sets CsvPath and Out, prints the
            %   API coverage once and runs it (AccuracyEvaluatorBase.runOracleBenchmarks).
            %   Returns the cell of evaluators.
            if nargin < 1 || isempty(trials), trials = 200; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 7; end
            if nargin < 5, csvPath = []; end
            if nargin < 6, out = []; end
            evaluators = nuga.validations.AccuracyEvaluatorBase.runOracleBenchmarks( ...
                'nuga.validations.SpacesAccuracyEvaluator', trials, seed, minDimensions, maxDimensions, csvPath, out);
        end

        function bad = cli(varargin)
            %CLI python -m nuga.validations spaces-oracle: name-value 'Trials' (1000), 'Seed' (42), 'Min' (2), 'Max' (8).
            %   Prints 'spaces-oracle: N unexpected failures' and returns N (see
            %   AccuracyEvaluatorBase.oracleCli).
            bad = nuga.validations.AccuracyEvaluatorBase.oracleCli('nuga.validations.SpacesAccuracyEvaluator', ...
                'spaces-oracle', varargin{:});
        end
    end

    methods
        function obj = SpacesAccuracyEvaluator(wittSpace, spaceName, trials, seed)
            %SPACESACCURACYEVALUATOR SpacesAccuracyEvaluator(wittSpace, spaceName = '', trials = 200, seed = 42).
            if nargin < 2 || isempty(spaceName), spaceName = ''; end
            if nargin < 3 || isempty(trials), trials = 200; end
            if nargin < 4 || isempty(seed), seed = 42; end
            obj@nuga.validations.AccuracyEvaluatorBase('Spaces', ...
                nuga.validations.OracleCommon.configurationNameOf(wittSpace, spaceName), wittSpace.Dimensions, trials, seed);
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            obj.WittSpace = wittSpace;
            obj.CanonicalSpace = wittSpace.toCanonicalSpace();
            obj.SylvesterSpace = wittSpace.toSylvesterSpace();

            n = obj.Dimensions;
            identity = eye(n);
            wittMetricD = double(wittSpace.getMetricWeightedColumnVectors(identity));
            canonicalMetricD = double(obj.CanonicalSpace.getMetricWeightedColumnVectors(identity));
            wittMetric = nuga.validations.DDMatrix.fromReal(wittMetricD);
            canonicalMetric = nuga.validations.DDMatrix.fromReal(canonicalMetricD);
            hadamard = nuga.validations.OracleCommon.exactHadamard(double(wittSpace.getHadamardMatrix()));

            obj.WittFrame = nuga.validations.OracleFrame('Witt', wittMetric, nuga.validations.DDMatrix.identity(n));
            obj.CanonicalFrame = nuga.validations.OracleFrame('canonical', canonicalMetric, hadamard);

            obj.StartupNotes = {};
            frameDefect = nuga.validations.DDMatrix.relativeDistance(hadamard.transpose() * wittMetric * hadamard, ...
                canonicalMetric);
            if frameDefect > 1e-28
                obj.StartupNotes{end + 1} = sprintf('[%s] warning: Hᵀ·M_W·H differs from M_C by %.3E (relative).', ...
                    obj.ConfigurationName, frameDefect);
            end
            sylvesterMetric = nuga.validations.DDMatrix.fromReal(obj.SylvesterSpace.getMetricWeightedColumnVectors(identity));
            sylvesterDefect = nuga.validations.DDMatrix.relativeDistance(sylvesterMetric, wittMetric);
            if sylvesterDefect > 0.0
                obj.StartupNotes{end + 1} = sprintf(['[%s] note: the Sylvester metric differs from the Witt metric by ', ...
                    '%.3E (relative); this rounding is charged to Sylvester''s algorithmic error.'], ...
                    obj.ConfigurationName, sylvesterDefect);
            end

            obj.CanonicalDiagonal = diag(canonicalMetricD);
            positive = sum(obj.CanonicalDiagonal > 0.0);
            negative = sum(obj.CanonicalDiagonal < 0.0);
            t = wittSpace.Tolerances;
            obj.Tol = nuga.validations.SpaceTolerances(t.Zero, t.Geometric, t.Equivalence, t.Rank, ...
                wittSpace.MetricCheckTolerance, positive, negative);

            obj.ContestantList = {
                nuga.validations.Contestant('Witt', 'W', obj.WittFrame, wittSpace), ...
                nuga.validations.Contestant('Sylvester', 'S', obj.WittFrame, obj.SylvesterSpace), ...
                nuga.validations.Contestant('Canonical', 'C', obj.CanonicalFrame, obj.CanonicalSpace)};
            obj.EuclideanSpace = [];
            if obj.IsEuclideanSignature
                obj.EuclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(n, wittSpace.Tolerances);
                euclideanMetric = nuga.validations.DDMatrix.fromReal( ...
                    obj.EuclideanSpace.getMetricWeightedColumnVectors(identity));
                d = nuga.validations.DDMatrix.relativeDistance(euclideanMetric, wittMetric);
                if d > 1e-28
                    obj.StartupNotes{end + 1} = sprintf(['[%s] warning: the Euclidean metric differs from the Witt ', ...
                        'metric by %.3E (relative).'], obj.ConfigurationName, d);
                end
                obj.ContestantList{end + 1} = nuga.validations.Contestant('Euclidean', 'E', obj.WittFrame, ...
                    obj.EuclideanSpace);
            end
            obj.CatalogList = obj.buildCatalog();
        end

        % ------------------------------------------------------------ configuration

        function tf = get.HasPositive(obj)
            tf = obj.Tol.Positive > 0;
        end

        function tf = get.IsIndefinite(obj)
            tf = obj.Tol.Positive > 0 && obj.Tol.Negative > 0;
        end

        function tf = get.IsEuclideanSignature(obj)
            tf = obj.Tol.Negative == 0;
        end

        function run(obj)
            %RUN Print the startup notes, then run the trials and print the report.
            for k = 1:numel(obj.StartupNotes)
                obj.Out(obj.StartupNotes{k});
            end
            run@nuga.validations.AccuracyEvaluatorBase(obj);
        end

        % ------------------------------------------------------------ null decision

        function d = nullDecision(obj, p, v)
            %NULLDECISION The oracle's IsNullVector decision for the DD vector v (|v|^2 <= Zero^2, or |<v, v>| / (mu*|v|^2) <= Equivalence).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            sizeSq = nuga.validations.DD.toDouble(nuga.validations.OracleCommon.dot(v, v));
            zeroSq = p.Tol.Zero * p.Tol.Zero;
            if obj.IsEuclideanSignature
                d = nuga.validations.DecisionValue(sizeSq <= zeroSq, sizeSq, zeroSq);
                return;
            end
            if sizeSq <= zeroSq
                d = nuga.validations.DecisionValue(true, sizeSq, zeroSq);
                return;
            end
            ratio = nuga.validations.DD.toDouble(abs(nuga.validations.OracleCommon.normSq(p.M, v))) / (p.Mu * sizeSq);
            decided = ratio <= p.Tol.Equivalence;
            ambiguous = ~decided && sizeSq <= 100.0 * zeroSq;
            d = nuga.validations.DecisionValue(decided, ratio, p.Tol.Equivalence, ambiguous);
        end

        % ------------------------------------------------------------ generation

        function x = generate(obj, random, home, stratum)
            %GENERATE The trial input in the home frame for stratum 0 (generic), 1 (near-threshold) or 2 (wide-range).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = obj.Dimensions;
            m = home.Metric;
            mu = home.MetricEntryScale;
            tol = obj.Tol;
            DDM = @nuga.validations.DDMatrix.fromReal;
            ddv = @nuga.validations.DD.dd;

            u = obj.uniform(random);
            v = obj.uniform(random);
            columns = obj.uniformMatrix(random, min(n, 3));
            if stratum == 2
                vectorScale = obj.wideScale(random, 60.0);
                u = u * vectorScale;
                v = v * vectorScale;
                columns = columns * obj.wideScale(random, 50.0);
            end

            if obj.IsIndefinite
                if stratum == 0
                    if random.next(2) == 0
                        nullish = obj.nullDirection(random, home);
                    else
                        nullish = nuga.validations.DDMatrix.fromVector(obj.genericNormal(random, home, 0));
                    end
                elseif stratum == 1
                    nullish = obj.tuneNull(random, home);
                else
                    if random.next(2) == 0
                        base = obj.nullDirection(random, home);
                    else
                        base = nuga.validations.DDMatrix.fromVector(obj.genericNormal(random, home, 0));
                    end
                    f = ddv(obj.powerOfTen(random, 100.0));
                    nullish = base.scale(f);
                end
            else
                gv = nuga.validations.DDMatrix.fromVector(obj.uniform(random));
                if stratum == 0
                    sz = 1.0;
                elseif stratum == 1
                    sz = obj.nearTarget(random, tol.Zero);
                else
                    sz = obj.powerOfTen(random, 100.0);
                end
                f = ddv(sz / gv.Norm);
                nullish = gv.scale(f);
            end

            if stratum == 2
                extra = 10.0 ^ (-8.0 * random.nextDouble());
            else
                extra = 1.0;
            end
            coefficientScale = 1.0 / sqrt(n) * extra;
            coefficients = nuga.validations.OracleCommon.skewReal(obj.uniformMatrix(random, n) * coefficientScale);
            coefficientsDd = DDM(coefficients);
            generator = coefficientsDd * m;
            rotor = nuga.validations.DDMatrix.exp(generator);

            frameA = obj.uniformMatrix(random, n);
            if stratum == 2
                frameA = frameA * obj.wideScale(random, 50.0);
            end
            frameB = rotor * DDM(frameA);
            subGrade = 1 + random.next(max(1, n - 1));
            subA = obj.uniformMatrix(random, subGrade);
            if stratum == 2
                subA = subA * obj.wideScale(random, 50.0);
            end
            subB = rotor * DDM(subA);
            frameWeights = zeros(n, 1);
            for i = 1:n
                frameWeights(i) = obj.weight(random);
            end
            subWeights = zeros(subGrade, 1);
            for i = 1:subGrade
                subWeights(i) = obj.weight(random);
            end

            reflectionCount = 1 + random.next(n + 1);
            normals = zeros(n, reflectionCount);
            for j = 1:reflectionCount
                normals(:, j) = obj.normal(random, home, stratum);
            end
            reflections = nuga.validations.OracleCommon.versor(m, DDM(normals), nuga.validations.DDMatrix.identity(n));

            dense = DDM(obj.uniformMatrix(random, n));

            if stratum == 0
                if random.next(2) == 0
                    testIsometry = reflections;
                else
                    testIsometry = dense;
                end
            elseif stratum == 1
                dirn = obj.direction(random, reflections);
                target = obj.nearTarget(random, tol.MetricCheck);
                testIsometry = obj.tune(reflections, dirn, ...
                    @(xx) nuga.validations.SpacesAccuracyEvaluator.gramQuantity(m, mu, xx, +1.0), target);
            else
                testIsometry = reflections.scale(ddv(obj.powerOfTen(random, 20.0)));
            end

            if stratum == 0
                if random.next(2) == 0
                    testSkew = generator;
                else
                    testSkew = dense;
                end
            elseif stratum == 1
                dirn = obj.direction(random, generator);
                target = obj.nearTarget(random, tol.Zero);
                testSkew = obj.tune(generator, dirn, ...
                    @(xx) nuga.validations.SpacesAccuracyEvaluator.skewQuantity(m, xx), target);
            else
                testSkew = generator.scale(ddv(obj.powerOfTen(random, 100.0)));
            end

            strict = obj.HasPositive && random.next(2) == 0;
            candidates = 1:n;
            if strict
                candidates = candidates(obj.CanonicalDiagonal(candidates) > 0.0);
            end
            basisGrade = 1 + random.next(numel(candidates));
            keys = zeros(1, numel(candidates));
            for t = 1:numel(candidates)
                keys(t) = random.next();
            end
            [~, order] = sort(keys);    % stable, as Python's sorted
            chosen = sort(candidates(order(1:basisGrade)));
            canonicalToHome = obj.CanonicalFrame.transportTo(home);
            basisColumns = nuga.validations.DDMatrix.wrap(canonicalToHome.A(:, chosen), n, basisGrade);
            testBasis = reflections * basisColumns;
            if stratum == 1
                dirn = obj.direction(random, testBasis);
                target = obj.nearTarget(random, tol.MetricCheck);
                testBasis = obj.tune(testBasis, dirn, ...
                    @(xx) nuga.validations.SpacesAccuracyEvaluator.columnGramQuantity(m, mu, xx, ~strict), target);
            elseif stratum == 2
                testBasis = testBasis.scale(ddv(obj.powerOfTen(random, 20.0)));
            end

            if random.next(2) == 0
                euclideanGrade = n;
            else
                euclideanGrade = 1 + random.next(n);
            end
            euclideanBasis = DDM(obj.orthonormal(obj.uniformMatrix(random, euclideanGrade)));
            if stratum == 1
                ident = nuga.validations.DDMatrix.identity(n);
                dirn = obj.direction(random, euclideanBasis);
                target = obj.nearTarget(random, tol.MetricCheck);
                euclideanBasis = obj.tune(euclideanBasis, dirn, ...
                    @(xx) nuga.validations.SpacesAccuracyEvaluator.columnGramQuantity(ident, 1.0, xx, false), target);
            elseif stratum == 2
                euclideanBasis = euclideanBasis.scale(ddv(obj.powerOfTen(random, 20.0)));
            end

            scaleValue = obj.scale(random, stratum);
            if stratum == 1
                dirn = obj.direction(random, reflections);
                target = obj.nearTarget(random, tol.MetricCheck);
                tuned = obj.tune(reflections, dirn, ...
                    @(xx) nuga.validations.SpacesAccuracyEvaluator.similarityQuantity(m, mu, xx), target);
                similarity = tuned.scale(ddv(scaleValue));
            else
                similarity = reflections.scale(ddv(scaleValue));
            end

            bladeGrade = random.next(n + 1);
            bladeWeight = obj.scale(random, 0);
            bladeBasis = DDM(obj.uniformMatrix(random, bladeGrade));
            plucker = double(nuga.validations.OracleKernels.pluckerCoordinates(bladeBasis, ddv(bladeWeight)));

            euclideanNormal = obj.uniform(random);
            if stratum == 2
                euclideanNormal = euclideanNormal * obj.wideScale(random, 60.0);
            end

            planeU = obj.uniform(random);
            planeV = obj.uniform(random);
            simple = nuga.validations.OracleCommon.outerProduct(nuga.validations.DDMatrix.fromVector(planeU), ...
                nuga.validations.DDMatrix.fromVector(planeV));

            index = random.next(n);                             % 0-based, as Python
            index2 = mod(index + 1 + random.next(n - 1), n);
            orthogonal = obj.orthonormal(obj.uniformMatrix(random, n));
            seed = random.next();
            randomGrade = random.next(n + 1);
            randomReflections = 1 + random.next(n);

            values = struct();
            values.Stratum = stratum;
            values.U = u;
            values.V = v;
            values.Nullish = nullish.toRealVector();
            values.Columns = columns;
            values.FrameA = frameA;
            values.FrameB = frameB.toReal();
            values.FrameWeights = frameWeights;
            values.SubA = subA;
            values.SubB = subB.toReal();
            values.SubWeights = subWeights;
            values.Coefficients = coefficients;
            values.Generator = generator.toReal();
            values.Rotor = rotor.toReal();
            values.Reflections = reflections.toReal();
            values.ReflectionCount = reflectionCount;
            values.Dense = dense.toReal();
            values.TestIsometry = testIsometry.toReal();
            values.TestSkew = testSkew.toReal();
            values.TestBasis = testBasis.toReal();
            values.TestBasisStrict = strict;
            values.TestEuclideanBasis = euclideanBasis.toReal();
            values.Similarity = similarity.toReal();
            values.Orthogonal = orthogonal;
            values.Scale = scaleValue;
            values.Weight = bladeWeight;
            values.Plucker = plucker(:);
            values.PluckerGrade = bladeGrade;
            values.EuclideanNormal = euclideanNormal;
            values.PlaneU = planeU;
            values.PlaneV = planeV;
            values.SimpleBivector = nuga.validations.OracleCommon.skewReal(simple.toReal());
            values.Seed = seed;
            values.Index = index + 1;                           % 1-based in MATLAB
            values.Index2 = index2 + 1;
            values.RandomGrade = randomGrade;
            values.RandomReflections = randomReflections;
            x = nuga.validations.ProblemRecord(nuga.validations.SpacesAccuracyEvaluator.KINDS, values, [], [], ...
                nuga.validations.SpacesAccuracyEvaluator.VECTORS);
        end

        function p = toProblem(obj, x, frame)
            %TOPROBLEM x.toProblem(frame, Tol), then attachEigen (the identity, as in Python).
            p = x.toProblem(frame, obj.Tol);
            p = nuga.validations.SpacesAccuracyEvaluator.attachEigen(p);
        end

        function p = transport(~, p, source, target)
            %TRANSPORT p.transport(source, target, p.PluckerGrade).
            p = p.transport(source, target, p.PluckerGrade);
        end

        function x = round(~, p)
            %ROUND p.round().
            x = p.round();
        end

        function q = perturb(~, p, random, delta)
            %PERTURB p.perturb(random, delta).
            q = p.perturb(random, delta);
        end
    end

    methods (Hidden)
        function c = contestantsImpl(obj)
            %CONTESTANTSIMPL The representations under test (served by the property Contestants).
            c = obj.ContestantList;
        end

        function f = homeFramesImpl(obj)
            %HOMEFRAMESIMPL The coordinate frames in which problems are drawn (property HomeFrames).
            f = {obj.WittFrame, obj.CanonicalFrame};
        end

        function s = strataImpl(~)
            %STRATAIMPL Names of the problem strata (property Strata).
            s = nuga.validations.SpacesAccuracyEvaluator.STRATA;
        end

        function c = catalogImpl(obj)
            %CATALOGIMPL The operation catalog (property Catalog).
            c = obj.CatalogList;
        end

        function t = coveredApiTypesImpl(~)
            %COVEREDAPITYPESIMPL Classes whose public methods the API coverage report counts.
            t = {'nuga.QuadraticSpaceBase', 'nuga.QuadraticSpace'};
        end

        % ------------------------------------------------------------ generation helpers

        function u = uniform(obj, random)
            %UNIFORM n x 1 vector of 2u - 1 draws (Python _uniform).
            u = zeros(obj.Dimensions, 1);
            for i = 1:obj.Dimensions
                u(i) = 2.0 * random.nextDouble() - 1.0;
            end
        end

        function m = uniformMatrix(obj, random, columns)
            %UNIFORMMATRIX n x columns matrix of uniform columns, drawn column by column (Python _uniform_matrix).
            m = zeros(obj.Dimensions, columns);
            for j = 1:columns
                m(:, j) = obj.uniform(random);
            end
        end

        function s = scale(obj, random, stratum)
            %SCALE +-magnitude: 10^(20*(2u - 1)) in stratum 2, otherwise a weight; the sign is drawn last (Python _scale).
            if stratum == 2
                magnitude = obj.powerOfTen(random, 20.0);
            else
                magnitude = obj.weight(random);
            end
            if random.next(2) == 0
                s = magnitude;
            else
                s = -magnitude;
            end
        end

        function v = genericNormal(obj, random, frame, sgn)
            %GENERICNORMAL A uniform vector with |<v, v>| / |v|^2 >= GENERIC_NORM_RATIO and the requested sign (0: any).
            for attempt = 1:5000
                v = obj.uniform(random);
                ratio = nuga.validations.SpacesAccuracyEvaluator.normRatio(frame, v);
                if sgn ~= 0 && sign(ratio) ~= sgn
                    continue;
                end
                if abs(ratio) >= nuga.validations.SpacesAccuracyEvaluator.GENERIC_NORM_RATIO
                    return;
                end
            end
            error('nuga:RuntimeError', 'Could not draw a generic normal.');
        end

        function x = nullDirection(obj, random, frame)
            %NULLDIRECTION An exactly null DD vector a + t*b from a positive a and a negative b (an indefinite metric only).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            a = nuga.validations.DDMatrix.fromVector(obj.genericNormal(random, frame, +1));
            b = nuga.validations.DDMatrix.fromVector(obj.genericNormal(random, frame, -1));
            qa = nuga.validations.OracleCommon.normSq(frame.Metric, a);
            qb = nuga.validations.OracleCommon.normSq(frame.Metric, b);
            c = nuga.validations.OracleCommon.dot(a, frame.Metric * b);
            t = (-c + sqrt(c * c - qa * qb)) / qb;
            x = a + b.scale(t);
        end

        function v = normal(obj, random, frame, stratum)
            %NORMAL A reflection normal: near-null in the near-threshold stratum of an indefinite metric, otherwise generic.
            if stratum == 1 && obj.IsIndefinite
                g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
                x = obj.nullDirection(random, frame);
                e = nuga.validations.DDMatrix.fromVector(obj.uniform(random));
                target = 10.0 ^ (-6.0 + 3.0 * random.nextDouble());
                f = nuga.validations.DD.dd(x.Norm / e.Norm);
                tuned = obj.tune(x, e.scale(f), ...
                    @(mm) abs(nuga.validations.SpacesAccuracyEvaluator.normRatio(frame, mm.toRealVector())), target);
                v = tuned.toRealVector();
                return;
            end
            v = obj.genericNormal(random, frame, 0);
        end

        function d = direction(obj, random, reference)
            %DIRECTION A uniform matrix of the shape of reference, scaled to its Frobenius norm.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            e = nuga.validations.DDMatrix.fromReal(obj.uniformMatrix(random, reference.Columns));
            f = nuga.validations.DD.dd(reference.Norm / e.Norm);
            d = e.scale(f);
        end

        function t = nearTarget(obj, random, threshold)
            %NEARTARGET threshold * 10^(1.5*(2u - 1)).
            t = threshold * obj.powerOfTen(random, 1.5);
        end

        function x = tuneNull(obj, r, frame)
            %TUNENULL A null direction moved until |<y, y>| / (mu*|y|^2) is near the Equivalence tolerance.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            x0 = obj.nullDirection(r, frame);
            e = nuga.validations.DDMatrix.fromVector(obj.uniform(r));
            f = nuga.validations.DD.dd(x0.Norm / e.Norm);
            e = e.scale(f);
            target = obj.nearTarget(r, obj.Tol.Equivalence);
            x = obj.tune(x0, e, @(y) nuga.validations.DD.toDouble(abs(nuga.validations.OracleCommon.normSq(frame.Metric, y))) ...
                / (frame.MetricEntryScale * nuga.validations.DD.toDouble(nuga.validations.OracleCommon.dot(y, y))), target);
        end

        % ------------------------------------------------------------ invocation helpers

        function v = blade(obj, s, unoriented)
            %BLADE OracleCommon.blade of a subspace of this dimension.
            if nargin < 3
                unoriented = false;
            end
            v = nuga.validations.OracleCommon.blade(s, obj.Dimensions, unoriented);
        end

        function v = span(~, m)
            %SPAN SpanValue of a double basis matrix (not the zero blade).
            v = nuga.validations.SpanValue(nuga.validations.DDMatrix.fromReal(double(m)), false);
        end

        function v = eigenDictionary(obj, dictionary)
            %EIGENDICTIONARY EigenSetValue of a struct array (Eigenvalue, Subspace) returned by the library.
            entries = cell(1, numel(dictionary));
            for t = 1:numel(dictionary)
                entries{t} = nuga.validations.EigenEntry(nuga.validations.DD.fromComplex(complex(dictionary(t).Eigenvalue)), ...
                    nuga.validations.OracleCommon.basisOf(dictionary(t).Subspace, obj.Dimensions), false);
            end
            v = nuga.validations.EigenSetValue(entries);
        end

        function v = subspaceDraw(obj, s, grade)
            %SUBSPACEDRAW |Q'Q - I| of a drawn subspace of the requested grade (+Inf for another grade or weight).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if s.SubspaceDimensions ~= grade || ~isfinite(double(s.Weight))
                v = nuga.validations.ScalarValue(Inf);
                return;
            end
            q = nuga.validations.OracleCommon.basisOf(s, obj.Dimensions);
            qt = q.transpose();
            d = qt * q - nuga.validations.DDMatrix.identity(grade);
            v = nuga.validations.ScalarValue(nuga.validations.DD.dd(d.Norm));
        end

        function terms = pluckerTerms(obj, plucker, grade)
            %PLUCKERTERMS Blade terms (struct array Indices, Value; 1-based indices) of Plucker coordinates.
            masks = nuga.validations.OracleKernels.subsets(obj.Dimensions, grade);
            terms = struct('Indices', cell(1, numel(masks)), 'Value', cell(1, numel(masks)));
            for i = 1:numel(masks)
                terms(i).Indices = nuga.validations.OracleKernels.maskIndices(masks(i));
                terms(i).Value = double(plucker(i));
            end
        end

        % ------------------------------------------------------------ catalog

        function catalog = buildCatalog(obj)
            %BUILDCATALOG The operations (a port of one long C# method; order as in Python).
            n = obj.Dimensions;
            DECISION = nuga.validations.OperationKind.DECISION;
            CONSISTENCY = nuga.validations.OperationKind.CONSISTENCY;
            CONSENSUS = nuga.validations.OperationKind.CONSENSUS;
            ops = {};
            applies = nuga.validations.TextValue('');

            % ---- Metric data ------------------------------------------------------------------
            ops{end + 1} = op('Metric data', 'GetMetricMatrix', {'getMetricMatrix'}, ...
                @(k, x) matOf(k.Space.getMetricMatrix()), @(p) nuga.validations.MatrixValue(p.M));
            ops{end + 1} = op('Metric data', 'GetMetricMatrixInverse', {'getMetricMatrixInverse'}, ...
                @(k, x) matOf(k.Space.getMetricMatrixInverse()), @(p) nuga.validations.MatrixValue(p.Frame.MetricInverse));
            ops{end + 1} = op('Metric data', 'GetMetricMatrixDiagonal', {'getMetricMatrixDiagonal'}, ...
                @(k, x) vecOf(k.Space.getMetricMatrixDiagonal()), @(p) nuga.validations.MatrixValue(diagonalOf(p.M)));
            ops{end + 1} = op('Metric data', 'MetricMatrixItem and MetricMatrixDiagonalItem', ...
                {'metricMatrixItem', 'metricMatrixDiagonalItem'}, @metricItems, ...
                @(p) nuga.validations.MatrixValue(p.M.append(diagonalOf(p.M))));
            ops{end + 1} = op('Metric data', 'Entry scale, rank, validity and dimensions', ...
                {'MetricEntryScale', 'MetricRank', 'isValid', 'Dimensions', 'BaseGrassmannSpace'}, @entryFlags, ...
                @(p) flagsOf(p.Mu, p.N, true, p.N, p.N), CONSISTENCY);
            ops{end + 1} = op('Metric data', 'Tolerances and MetricCheckTolerance', {'Tolerances', 'MetricCheckTolerance'}, ...
                @tolerancesFlags, ...
                @(p) flagsOf(p.Tol.Zero, p.Tol.Geometric, p.Tol.Equivalence, p.Tol.Rank, p.Tol.MetricCheck), CONSISTENCY);
            ops{end + 1} = op('Metric data', 'InversePseudoscalarWeight', {'inversePseudoscalarWeight'}, ...
                @(k, x) numOf(k.Space.inversePseudoscalarWeight()), @inversePseudoscalarTruth);
            ops{end + 1} = op('Metric data', 'MetricMatrixDeterminant', {'MetricMatrixDeterminant'}, @determinantValue, ...
                @(p) nuga.validations.ScalarValue(p.M.determinant()));
            ops{end + 1} = op('Metric data', 'MetricMatrixDeterminant (inverse value)', {'MetricMatrixDeterminant'}, ...
                @determinantInverse, @(p) nuga.validations.ScalarValue(nuga.validations.DD.ONE / p.M.determinant()));
            ops{end + 1} = op('Metric data', 'Signature flags', ...
                {'IsDegenerate', 'IsPositiveDefinite', 'IsNegativeDefinite', 'IsDefinite', 'IsEuclidean', ...
                'IsNonEuclidean', 'IsGalilean', 'IsPseudoEuclidean'}, ...
                @(k, x) getFlags(k.Space, {'IsDegenerate', 'IsPositiveDefinite', 'IsNegativeDefinite', 'IsDefinite', ...
                'IsEuclidean', 'IsNonEuclidean', 'IsGalilean', 'IsPseudoEuclidean'}), @signatureTruth, CONSISTENCY);
            ops{end + 1} = op('Metric data', 'Representation flags', ...
                {'IsDiagonal', 'IsNonDiagonal', 'IsNonEuclideanDiagonal', 'IsMinkowski'}, ...
                @(k, x) getFlags(k.Space, {'IsDiagonal', 'IsNonDiagonal', 'IsNonEuclideanDiagonal', 'IsMinkowski'}), ...
                @representationTruth, CONSISTENCY);
            ops{end + 1} = op('Metric data', 'Representation tags (evaluated only)', {'MetricMatrixKind', 'IsCanonical'}, ...
                @representationTags, @(p) flagsOf(true, true), CONSISTENCY);
            ops{end + 1} = op('Metric data', 'IsSameMetric (itself)', {'isSameMetric'}, ...
                @(k, x) flagsOf(k.Space.isSameMetric(k.Space)), @(p) flagsOf(true), CONSISTENCY);
            canonicalSpectrum = nuga.validations.MatrixValue(nuga.validations.OracleCommon.columnDd(sort(obj.CanonicalDiagonal)));
            ops{end + 1} = op('Metric data', 'ToSylvesterSpace (metric spectrum)', {'toSylvesterSpace'}, ...
                @(k, x) sylvesterSpectrum(k.Space.toSylvesterSpace()), @(p) canonicalSpectrum);
            ops{end + 1} = op('Metric data', 'ToSylvesterSpace (orthogonal frame, metric spectrum)', {'toSylvesterSpace'}, ...
                @(k, x) sylvesterSpectrum(k.Space.toSylvesterSpace(x.Orthogonal)), @(p) canonicalSpectrum);

            % ---- Kernels ----------------------------------------------------------------------
            ops{end + 1} = op('Kernels', 'InnerProduct', {'innerProduct'}, ...
                @(k, x) numOf(k.Space.innerProduct(x.U, x.V)), ...
                @(p) nuga.validations.ScalarValue(dotDd(p.U, p.M * p.V), p.Mu * p.U.Norm * p.V.Norm));
            ops{end + 1} = op('Kernels', 'NormSquared', {'normSquared'}, ...
                @(k, x) numOf(k.Space.normSquared(x.U)), ...
                @(p) nuga.validations.ScalarValue(normSqDd(p.M, p.U), p.Mu * p.U.Norm * p.U.Norm));
            ops{end + 1} = op('Kernels', 'NormSquared (null-test vector)', {'normSquared'}, ...
                @(k, x) numOf(k.Space.normSquared(x.Nullish)), ...
                @(p) nuga.validations.ScalarValue(normSqDd(p.M, p.Nullish), p.Mu * p.Nullish.Norm * p.Nullish.Norm));
            ops{end + 1} = op('Kernels', 'DistanceSquared', {'distanceSquared'}, ...
                @(k, x) numOf(k.Space.distanceSquared(x.U, x.V)), @distanceSquaredTruth);
            ops{end + 1} = op('Kernels', 'Norm', {'norm'}, @(k, x) numOf(k.Space.norm(x.U)), ...
                @(p) nuga.validations.ScalarValue(sqrt(abs(normSqDd(p.M, p.U)))));
            ops{end + 1} = op('Kernels', 'Distance', {'distance'}, @(k, x) numOf(k.Space.distance(x.U, x.V)), ...
                @(p) nuga.validations.ScalarValue(sqrt(abs(normSqDd(p.M, p.U - p.V)))));
            ops{end + 1} = op('Kernels', 'GetMetricWeightedVector', {'getMetricWeightedVector'}, ...
                @(k, x) vecOf(k.Space.getMetricWeightedVector(x.U)), ...
                @(p) nuga.validations.MatrixValue(p.M * p.U, p.Mu * p.U.Norm));
            ops{end + 1} = op('Kernels', 'GetMetricWeightedColumnVectors', {'getMetricWeightedColumnVectors'}, ...
                @(k, x) matOf(k.Space.getMetricWeightedColumnVectors(x.Columns)), ...
                @(p) nuga.validations.MatrixValue(p.M * p.Columns, p.Mu * p.Columns.Norm));
            ops{end + 1} = op('Kernels', 'GetMetricGramMatrix', {'getMetricGramMatrix'}, ...
                @(k, x) matOf(k.Space.getMetricGramMatrix(x.Columns)), @gramMatrixTruth);

            % ---- Bases and frames -------------------------------------------------------------
            ops{end + 1} = op('Bases', 'BasisVector', {'basisVector'}, ...
                @(k, x) nuga.validations.StorageValue(double(k.Space.basisVector(x.Index))), ...
                @(p) nuga.validations.StorageValue(nuga.validations.OracleCommon.unitColumns(p.N, p.Index).toColumnMajorArray()), ...
                CONSISTENCY);
            ops{end + 1} = op('Bases', 'BasisColumnVectors (pair and list)', {'basisColumnVectors'}, @basisColumnVectors, ...
                @(p) nuga.validations.StorageValue([ ...
                nuga.validations.OracleCommon.unitColumns(p.N, p.Index, p.Index2).toColumnMajorArray(); ...
                nuga.validations.OracleCommon.unitColumns(p.N, p.Index2, p.Index).toColumnMajorArray()]), CONSISTENCY);
            ops{end + 1} = op('Bases', 'GetReciprocalFrame (square frame)', {'getReciprocalFrame'}, ...
                @(k, x) matOf(k.Space.getReciprocalFrame(x.FrameA)), @(p) reciprocalTruth(p, p.FrameA));
            ops{end + 1} = op('Bases', 'GetReciprocalFrame (columns)', {'getReciprocalFrame'}, ...
                @(k, x) matOf(k.Space.getReciprocalFrame(x.Columns)), @(p) reciprocalTruth(p, p.Columns));
            ops{end + 1} = op('Bases', 'ConcatenateBases', {'concatenateBases'}, ...
                @(k, x) obj.span(k.Space.concatenateBases({k.Space.vector(x.U, 'Weight', 1.0), ...
                k.Space.vector(x.V, 'Weight', 1.0)})), @concatenateTruth);

            % ---- Decisions --------------------------------------------------------------------
            ops{end + 1} = op('Decisions', 'IsNullVector', {'isNullVector'}, ...
                @(k, x) decide(k.Space.isNullVector(x.Nullish)), @(p) obj.nullDecision(p, p.Nullish), DECISION);
            ops{end + 1} = op('Decisions', 'IsMetricIsometry', {'isMetricIsometry'}, ...
                @(k, x) decide(k.Space.isMetricIsometry(x.TestIsometry)), @(p) gramDecision(p, p.TestIsometry, +1.0), DECISION);
            ops{end + 1} = op('Decisions', 'IsIsometryMap', {'isIsometryMap'}, ...
                @(k, x) decide(k.Space.isIsometryMap(x.TestIsometry)), @(p) gramDecision(p, p.TestIsometry, +1.0), DECISION);
            ops{end + 1} = op('Decisions', 'IsAntiIsometryMap', {'isAntiIsometryMap'}, ...
                @(k, x) decide(k.Space.isAntiIsometryMap(x.TestIsometry)), @(p) gramDecision(p, p.TestIsometry, -1.0), ...
                DECISION);
            ops{end + 1} = op('Decisions', 'GramMatchesEuclidean', {'gramMatchesEuclidean'}, ...
                @(k, x) decide(k.Space.gramMatchesEuclidean(x.TestEuclideanBasis, 1.0)), ...
                @(p) squareGramDecision(p, p.TestEuclideanBasis, +1.0), DECISION);
            ops{end + 1} = op('Decisions', 'GramMatchesEuclidean (anti-isometry test)', {'gramMatchesEuclidean'}, ...
                @(k, x) decide(k.Space.gramMatchesEuclidean(x.TestEuclideanBasis, -1.0)), ...
                @(p) squareGramDecision(p, p.TestEuclideanBasis, -1.0), DECISION);
            ops{end + 1} = op('Decisions', 'CheckColumnEuclideanGram (strict)', {'checkColumnEuclideanGram'}, ...
                @(k, x) decide(k.Space.checkColumnEuclideanGram(x.TestEuclideanBasis, false)), ...
                @(p) columnDecision(p, p.TestEuclideanBasis, false, true), DECISION);
            ops{end + 1} = op('Decisions', 'CheckColumnEuclideanGram (pseudo)', {'checkColumnEuclideanGram'}, ...
                @(k, x) decide(k.Space.checkColumnEuclideanGram(x.TestEuclideanBasis, true)), ...
                @(p) columnDecision(p, p.TestEuclideanBasis, true, true), DECISION);
            ops{end + 1} = op('Decisions', 'IsMetricOrthonormal', {'isMetricOrthonormal'}, ...
                @(k, x) decide(k.Space.isMetricOrthonormal(x.TestBasis)), ...
                @(p) columnDecision(p, p.TestBasis, false, false), DECISION);
            ops{end + 1} = op('Decisions', 'IsMetricPseudoOrthonormal', {'isMetricPseudoOrthonormal'}, ...
                @(k, x) decide(k.Space.isMetricPseudoOrthonormal(x.TestBasis)), ...
                @(p) columnDecision(p, p.TestBasis, true, false), DECISION);
            ops{end + 1} = op('Decisions', 'IsMetricSkewSymmetric', {'isMetricSkewSymmetric'}, ...
                @(k, x) decide(k.Space.isMetricSkewSymmetric(x.TestSkew)), @skewDecision, DECISION);
            ops{end + 1} = op('Decisions', 'IsSimilarityMap', {'isSimilarityMap'}, ...
                @(k, x) decide(k.Space.isSimilarityMap(x.Similarity)), @similarityDecision, DECISION);
            ops{end + 1} = op('Decisions', 'IsBivectorExp (rotor exp(L))', {'isBivectorExp'}, ...
                @(k, x) decide(k.Space.isBivectorExp(x.Rotor)), @(p) gramDecision(p, p.Rotor, +1.0), DECISION);
            ops{end + 1} = op('Decisions', 'IsBivectorExp (odd reflection product)', {'isBivectorExp'}, ...
                @(k, x) decide(k.Space.isBivectorExp(x.Reflections)), @oddReflectionTruth, DECISION);
            ops{end + 1} = op('Decisions', 'IsBivectorExp (dense map)', {'isBivectorExp'}, ...
                @(k, x) decide(k.Space.isBivectorExp(x.Dense)), @(p) gramDecision(p, p.Dense, +1.0), DECISION);

            % ---- Similarity fits --------------------------------------------------------------
            ops{end + 1} = op('Similarity', 'GetSimilarityMapRatio (residual)', {'getSimilarityMapRatio'}, ...
                @(k, x) numOf(k.Space.getSimilarityMapRatio(x.Similarity)), @similarityResidualTruth);
            ops{end + 1} = op('Similarity', 'GetSimilarityMapRatio (σ)', {'getSimilarityMapRatio'}, ...
                @similaritySigmaOf, @similaritySigmaTruth);
            ops{end + 1} = op('Similarity', 'GetEuclideanSimilarityMapRatio (residual)', {'getEuclideanSimilarityMapRatio'}, ...
                @(k, x) numOf(k.Space.getEuclideanSimilarityMapRatio(x.Similarity)), @euclideanResidualTruth);
            ops{end + 1} = op('Similarity', 'GetEuclideanSimilarityMapRatio (σ)', {'getEuclideanSimilarityMapRatio'}, ...
                @euclideanSigmaOf, @euclideanSigmaTruth);
            ops{end + 1} = op('Similarity', 'EstimateSimilarityScaleSquared (similarity)', {'estimateSimilarityScaleSquared'}, ...
                @(k, x) numOf(k.Space.estimateSimilarityScaleSquared(x.Similarity)), ...
                @(p) nuga.validations.ScalarValue(nuga.validations.SpacesAccuracyEvaluator.scaleSquared(p, p.Similarity)));
            ops{end + 1} = op('Similarity', 'EstimateSimilarityScaleSquared (dense map)', {'estimateSimilarityScaleSquared'}, ...
                @(k, x) numOf(k.Space.estimateSimilarityScaleSquared(x.Dense)), ...
                @(p) nuga.validations.ScalarValue(nuga.validations.SpacesAccuracyEvaluator.scaleSquared(p, p.Dense), ...
                p.Mu * p.Dense.Norm ^ 2 / p.N));
            ops{end + 1} = op('Similarity', 'EstimateSimilarityScale (similarity)', {'estimateSimilarityScale'}, ...
                @(k, x) numOf(k.Space.estimateSimilarityScale(x.Similarity)), @(p) scaleTruth(p, p.Similarity));
            ops{end + 1} = op('Similarity', 'EstimateSimilarityScale (dense map)', {'estimateSimilarityScale'}, ...
                @(k, x) numOf(k.Space.estimateSimilarityScale(x.Dense)), @(p) scaleTruth(p, p.Dense));

            % ---- Optimal maps -----------------------------------------------------------------
            ops{end + 1} = op('Optimal maps', 'GetOptimalFrameRotationMatrix', {'getOptimalFrameRotationMatrix'}, ...
                @(k, x) matOf(k.Space.getOptimalFrameRotationMatrix(x.FrameA, x.FrameB, [])), ...
                @(p) mapTruth(p, p.FrameA, p.FrameB, true, false, 'rotation fit'));
            ops{end + 1} = op('Optimal maps', 'GetOptimalFrameRotationMatrix (weighted)', {'getOptimalFrameRotationMatrix'}, ...
                @(k, x) matOf(k.Space.getOptimalFrameRotationMatrix(x.FrameA, x.FrameB, x.FrameWeights)), ...
                @(p) mapTruth(p, p.FrameA, p.FrameB, true, false, 'weighted rotation fit'));
            ops{end + 1} = op('Optimal maps', 'GetOptimalFrameIsometryMatrix', {'getOptimalFrameIsometryMatrix'}, ...
                @(k, x) matOf(k.Space.getOptimalFrameIsometryMatrix(x.FrameA, x.FrameB, [])), ...
                @(p) mapTruth(p, p.FrameA, p.FrameB, false, false, 'isometry fit'));
            ops{end + 1} = op('Optimal maps', 'GetOptimalFrameIsometryMatrix (weighted)', {'getOptimalFrameIsometryMatrix'}, ...
                @(k, x) matOf(k.Space.getOptimalFrameIsometryMatrix(x.FrameA, x.FrameB, x.FrameWeights)), ...
                @(p) mapTruth(p, p.FrameA, p.FrameB, false, false, 'weighted isometry fit'));
            ops{end + 1} = op('Optimal maps', 'GetOptimalSubspaceRotationMatrix', {'getOptimalSubspaceRotationMatrix'}, ...
                @(k, x) matOf(k.Space.getOptimalSubspaceRotationMatrix(x.SubA, x.SubB, [])), ...
                @(p) mapTruth(p, p.SubA, p.SubB, true, true, 'subspace rotation fit'));
            ops{end + 1} = op('Optimal maps', 'GetOptimalSubspaceRotationMatrix (weighted)', ...
                {'getOptimalSubspaceRotationMatrix'}, ...
                @(k, x) matOf(k.Space.getOptimalSubspaceRotationMatrix(x.SubA, x.SubB, x.SubWeights)), ...
                @(p) mapTruth(p, p.SubA, p.SubB, true, true, 'weighted subspace rotation fit'));
            ops{end + 1} = op('Optimal maps', 'GetOptimalFrameRotationMatrixViaNewton', ...
                {'getOptimalFrameRotationMatrixViaNewton'}, ...
                @(k, x) matOf(k.Space.getOptimalFrameRotationMatrixViaNewton(x.FrameA, x.FrameB)), ...
                @(p) mapTruth(p, p.FrameA, p.FrameB, true, false, 'Newton rotation fit'));
            ops{end + 1} = op('Optimal maps', 'GetOptimalFrameIsometryMatrixViaNewton', ...
                {'getOptimalFrameIsometryMatrixViaNewton'}, ...
                @(k, x) matOf(k.Space.getOptimalFrameIsometryMatrixViaNewton(x.FrameA, x.FrameB)), ...
                @(p) mapTruth(p, p.FrameA, p.FrameB, false, false, 'Newton isometry fit'));
            ops{end + 1} = op('Optimal maps', 'AlignBases', {'alignBases'}, @(k, x) alignInvoke(k, x, n), @alignTruth);
            ops{end + 1} = op('Optimal maps', 'ValidateFramePair (valid pair)', {'validateFramePair'}, @validateValid, ...
                @(p) flagsOf(true), CONSISTENCY);
            ops{end + 1} = op('Optimal maps', 'ValidateFramePair (column mismatch)', {'validateFramePair'}, ...
                @validateMismatch, @validateMismatchTruth, CONSISTENCY);

            % ---- Subspace builders ------------------------------------------------------------
            ops{end + 1} = op('Subspace builders', 'Scalar', {'scalar'}, @(k, x) obj.blade(k.Space.scalar(x.Weight)), ...
                @(p) nuga.validations.BladeValue.fromBasis(nuga.validations.DDMatrix(p.N, 0), p.Weight));
            ops{end + 1} = op('Subspace builders', 'ScalarZero', {'scalarZero'}, @(k, x) obj.blade(k.Space.scalarZero()), ...
                @(p) nuga.validations.BladeValue.fromBasis(nuga.validations.DDMatrix(p.N, 0), nuga.validations.DD.ZERO));
            ops{end + 1} = op('Subspace builders', 'Pseudoscalar', {'pseudoscalar'}, ...
                @(k, x) obj.blade(k.Space.pseudoscalar(x.Weight)), ...
                @(p) nuga.validations.BladeValue.fromBasis(nuga.validations.DDMatrix.identity(p.N), p.Weight));
            ops{end + 1} = op('Subspace builders', 'Vector (vector, weight)', {'vector'}, ...
                @(k, x) obj.blade(k.Space.vector(x.U, 'Weight', x.Weight)), @(p) vectorTruth(p, p.Weight));
            ops{end + 1} = op('Subspace builders', 'Vector (coordinates)', {'vector'}, ...
                @(k, x) obj.blade(vectorFromCoordinates(k.Space, x.U)), @(p) vectorTruth(p, nuga.validations.DD.ONE));
            ops{end + 1} = op('Subspace builders', 'VectorZero', {'vectorZero'}, @(k, x) obj.blade(k.Space.vectorZero()), ...
                @(p) zeroVectorBlade(p.N));
            ops{end + 1} = op('Subspace builders', 'BasisSubspace (one index)', {'basisSubspace'}, ...
                @(k, x) obj.blade(k.Space.basisSubspace(x.Index, 'Weight', x.Weight)), ...
                @(p) nuga.validations.BladeValue.fromBasis(nuga.validations.OracleCommon.unitColumns(p.N, p.Index), p.Weight));
            ops{end + 1} = op('Subspace builders', 'BasisSubspace (two indices)', {'basisSubspace'}, ...
                @(k, x) obj.blade(k.Space.basisSubspace(x.Index, x.Index2, 'Weight', x.Weight)), ...
                @(p) nuga.validations.BladeValue.fromBasis(nuga.validations.OracleCommon.unitColumns(p.N, p.Index, p.Index2), ...
                p.Weight));
            ops{end + 1} = op('Subspace builders', 'BasisSubspace (index list)', {'basisSubspace'}, ...
                @(k, x) obj.blade(k.Space.basisSubspace(x.Index2, x.Index)), ...
                @(p) nuga.validations.BladeValue.fromBasis(nuga.validations.OracleCommon.unitColumns(p.N, p.Index2, p.Index), ...
                nuga.validations.DD.ONE));
            ops{end + 1} = op('Subspace builders', 'BasisSubspaces (all grades)', {'basisSubspaces'}, ...
                @(k, x) nuga.validations.OracleCommon.bladeList(k.Space.basisSubspaces(), n), ...
                @(p) coordinateBlades(p.N, 0:p.N));
            ops{end + 1} = op('Subspace builders', 'BasisSubspaces (one grade)', {'basisSubspaces'}, ...
                @(k, x) nuga.validations.OracleCommon.bladeList(k.Space.basisSubspaces(x.RandomGrade), n), ...
                @(p) coordinateBlades(p.N, p.RandomGrade));
            ops{end + 1} = op('Subspace builders', 'BivectorSubspace (vectors)', {'bivectorSubspace'}, ...
                @(k, x) obj.blade(k.Space.bivectorSubspace(x.U, x.V, x.Weight)), @(p) builtBlade(p, p.U.append(p.V), p.Weight));
            ops{end + 1} = op('Subspace builders', 'BivectorSubspace (arrays)', {'bivectorSubspace'}, ...
                @(k, x) obj.blade(k.Space.bivectorSubspace(x.U.', x.V.', x.Weight)), ...
                @(p) builtBlade(p, p.U.append(p.V), p.Weight));
            if n == 2
                ops{end + 1} = op('Subspace builders', 'BivectorSubspace2D', {'bivectorSubspace2d'}, ...
                    @(k, x) obj.blade(k.Space.bivectorSubspace2d(x.Coefficients(1, 2))), ...
                    @(p) nuga.validations.BladeValue.fromBasis(nuga.validations.DDMatrix.identity(2), p.Coefficients.A(1, 2)));
            end
            if n == 3
                ops{end + 1} = op('Subspace builders', 'BivectorSubspace3D (unoriented)', {'bivectorSubspace3d'}, ...
                    @(k, x) obj.blade(k.Space.bivectorSubspace3d(x.Coefficients(1, 2), x.Coefficients(1, 3), ...
                    x.Coefficients(2, 3)), true), @bivector3dTruth);
            end
            ops{end + 1} = op('Subspace builders', 'BivectorSubspaceFromMatrix (simple)', {'bivectorSubspaceFromMatrix'}, ...
                @(k, x) obj.blade(k.Space.bivectorSubspaceFromMatrix(x.SimpleBivector)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.bladeOfSimpleBivector(p.SimpleBivector));
            ops{end + 1} = op('Subspace builders', 'BivectorSubspaceFromMatrix (general skew)', ...
                {'bivectorSubspaceFromMatrix'}, ...
                @(k, x) obj.blade(k.Space.bivectorSubspaceFromMatrix(x.Coefficients)), @generalSkewTruth);
            ops{end + 1} = op('Subspace builders', 'Subspace (matrix)', {'subspace'}, ...
                @(k, x) obj.blade(k.Space.subspace(x.Columns, x.Weight, false)), @(p) builtBlade(p, p.Columns, p.Weight));
            ops{end + 1} = op('Subspace builders', 'Subspace (matrix, assumed orthonormal)', {'subspace'}, ...
                @(k, x) obj.blade(k.Space.subspace(x.TestEuclideanBasis, x.Weight, true)), @assumedOrthonormalTruth);
            ops{end + 1} = op('Subspace builders', 'Subspace (vector list)', {'subspace'}, ...
                @(k, x) obj.blade(k.Space.subspace(num2cell(x.Columns, 1), x.Weight, false)), ...
                @(p) builtBlade(p, p.Columns, p.Weight));
            ops{end + 1} = op('Subspace builders', 'SubspaceFromRows', {'subspaceFromRows'}, ...
                @(k, x) obj.blade(k.Space.subspaceFromRows(x.Columns.', x.Weight, false)), ...
                @(p) builtBlade(p, p.Columns, p.Weight));
            ops{end + 1} = op('Subspace builders', 'SubspaceFromColumns', {'subspaceFromColumns'}, ...
                @(k, x) obj.blade(k.Space.subspaceFromColumns(x.Columns, x.Weight, false)), ...
                @(p) builtBlade(p, p.Columns, p.Weight));
            ops{end + 1} = op('Subspace builders', 'Subspace (Plücker dictionary)', {'subspace'}, ...
                @(k, x) obj.blade(k.Space.subspace(obj.pluckerTerms(x.Plucker, x.PluckerGrade))), ...
                @(p) nuga.validations.BladeValue(p.N, p.PluckerGrade, p.Plucker.A));
            ops{end + 1} = op('Subspace builders', 'HyperplaneFromEuclideanNormal (unoriented)', ...
                {'hyperplaneFromEuclideanNormal'}, ...
                @(k, x) obj.blade(k.Space.hyperplaneFromEuclideanNormal(x.EuclideanNormal, x.Weight), true), @hyperplaneTruth);

            % ---- Bivector builders ------------------------------------------------------------
            ops{end + 1} = op('Bivector builders', 'BivectorFromCoefficientsMatrix', {'bivectorFromCoefficientsMatrix'}, ...
                @(k, x) bivectorOf(k.Space.bivectorFromCoefficientsMatrix(x.Coefficients)), ...
                @(p) nuga.validations.MatrixValue(p.Coefficients));
            ops{end + 1} = op('Bivector builders', 'BivectorFromIsometryGeneratorMatrix', ...
                {'bivectorFromIsometryGeneratorMatrix'}, ...
                @(k, x) bivectorOf(k.Space.bivectorFromIsometryGeneratorMatrix(x.Generator)), ...
                @(p) nuga.validations.MatrixValue(p.Generator * p.Frame.MetricInverse));
            ops{end + 1} = op('Bivector builders', 'BivectorFromRotorMatrix', {'bivectorFromRotorMatrix'}, ...
                @(k, x) bivectorOf(k.Space.bivectorFromRotorMatrix(x.Rotor)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.rotorLogTruth(p, true));
            ops{end + 1} = op('Bivector builders', 'BivectorFromRotorSimilitude', {'bivectorFromRotorSimilitude'}, ...
                @(k, x) bivectorOf(k.Space.bivectorFromRotorSimilitude(k.Space.similitudeFromIsometryMatrix(x.Rotor, 1.0))), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.rotorLogTruth(p, true));
            ops{end + 1} = op('Bivector builders', 'ZeroBivector', {'zeroBivector'}, @zeroBivector, ...
                @(p) nuga.validations.StorageValue(zeros(p.N * p.N, 1)), CONSISTENCY);
            ops{end + 1} = op('Bivector builders', 'BivectorFromOuterProduct', {'bivectorFromOuterProduct'}, ...
                @(k, x) bivectorOf(k.Space.bivectorFromOuterProduct(x.U, x.V)), ...
                @(p) nuga.validations.MatrixValue(outerDd(p.U, p.V), p.U.Norm * p.V.Norm));
            ops{end + 1} = op('Bivector builders', 'BivectorFromSubspace', {'bivectorFromSubspace'}, ...
                @(k, x) bivectorOf(k.Space.bivectorFromSubspace(k.Space.bivectorSubspace(x.U, x.V, 1.0))), ...
                @bivectorFromSubspaceTruth);
            ops{end + 1} = op('Bivector builders', 'BivectorFromSubspaceSum', {'bivectorFromSubspaceSum'}, ...
                @subspaceSumInvoke, @subspaceSumTruth);

            % ---- Similitude builders ----------------------------------------------------------
            ops{end + 1} = op('Similitude builders', 'Similitude', {'similitude'}, ...
                @(k, x) similitudeMapOf(k, k.Space.similitude(x.Columns, x.Scale)), ...
                @(p) similitudeTruth(p, p.Columns, p.Scale));
            ops{end + 1} = op('Similitude builders', 'SimilitudeFromIsometryMatrix', {'similitudeFromIsometryMatrix'}, ...
                @(k, x) similitudeMapOf(k, k.Space.similitudeFromIsometryMatrix(x.Reflections, x.Scale)), @fromIsometryTruth);
            ops{end + 1} = op('Similitude builders', 'SimilitudeFromSimilarityMatrix', {'similitudeFromSimilarityMatrix'}, ...
                @(k, x) similitudeMapOf(k, k.Space.similitudeFromSimilarityMatrix(x.Similarity)), @fromSimilarityTruth);
            ops{end + 1} = op('Similitude builders', 'SimilitudeFromBivectorCoefficientsMatrix', ...
                {'similitudeFromBivectorCoefficientsMatrix'}, ...
                @(k, x) similitudeMapOf(k, k.Space.similitudeFromBivectorCoefficientsMatrix(x.Coefficients)), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.DDMatrix.exp(p.Coefficients * p.M)));
            ops{end + 1} = op('Similitude builders', 'SimilitudeFromBivectorIsometryGeneratorMatrix', ...
                {'similitudeFromBivectorIsometryGeneratorMatrix'}, ...
                @(k, x) similitudeMapOf(k, k.Space.similitudeFromBivectorIsometryGeneratorMatrix(x.Generator)), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.DDMatrix.exp(p.Generator)));
            ops{end + 1} = op('Similitude builders', 'SimilitudeFromBivector (2-blade, scale)', {'similitudeFromBivector'}, ...
                @(k, x) similitudeMapOf(k, k.Space.similitudeFromBivector(k.Space.bivectorSubspace(x.PlaneU, x.PlaneV, 1.0), ...
                x.Scale)), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.DDMatrix.exp(outerDd(p.PlaneU, p.PlaneV) * p.M).scale(p.Scale)));
            ops{end + 1} = op('Similitude builders', 'SimilitudeFromBivector (bivector)', {'similitudeFromBivector'}, ...
                @(k, x) similitudeMapOf(k, k.Space.similitudeFromBivector(k.Space.bivectorFromCoefficientsMatrix(x.Coefficients))), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.DDMatrix.exp(p.Coefficients * p.M)));
            ops{end + 1} = op('Similitude builders', 'IdentitySimilitude', {'identitySimilitude'}, ...
                @(k, x) similitudeMapOf(k, k.Space.identitySimilitude(x.Scale)), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.DDMatrix.identity(p.N).scale(p.Scale)));

            % ---- Generators -------------------------------------------------------------------
            ops{end + 1} = op('Generators', 'BivectorIsometryGeneratorFromCoefficientsMatrix', ...
                {'bivectorIsometryGeneratorFromCoefficientsMatrix'}, ...
                @(k, x) matOf(k.Space.bivectorIsometryGeneratorFromCoefficientsMatrix(x.Coefficients)), ...
                @(p) nuga.validations.MatrixValue(p.Coefficients * p.M));
            ops{end + 1} = op('Generators', 'BivectorCoefficientsFromIsometryGeneratorMatrix', ...
                {'bivectorCoefficientsFromIsometryGeneratorMatrix'}, ...
                @(k, x) matOf(k.Space.bivectorCoefficientsFromIsometryGeneratorMatrix(x.Generator)), ...
                @(p) nuga.validations.MatrixValue(p.Generator * p.Frame.MetricInverse));
            ops{end + 1} = op('Generators', 'BivectorCoefficientsMatrixFromRotorMatrix', ...
                {'bivectorCoefficientsMatrixFromRotorMatrix'}, ...
                @(k, x) matOf(k.Space.bivectorCoefficientsMatrixFromRotorMatrix(x.Rotor)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.rotorLogTruth(p, true));
            ops{end + 1} = op('Generators', 'BivectorIsometryGeneratorMatrixFromRotorMatrix', ...
                {'bivectorIsometryGeneratorMatrixFromRotorMatrix'}, ...
                @(k, x) matOf(k.Space.bivectorIsometryGeneratorMatrixFromRotorMatrix(x.Rotor)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.rotorLogTruth(p, false));

            % ---- Eigenspaces ------------------------------------------------------------------
            ops{end + 1} = op('Eigenspaces', 'GetStandardEigenspaces (reflection product)', {'getStandardEigenspaces'}, ...
                @(k, x) obj.eigenDictionary(k.Space.getStandardEigenspaces(x.Reflections)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.standardSet( ...
                nuga.validations.SpacesAccuracyEvaluator.eigenReflections(p), p.Reflections));
            ops{end + 1} = op('Eigenspaces', 'GetGeneralizedEigenspaces (reflection product)', {'getGeneralizedEigenspaces'}, ...
                @(k, x) obj.eigenDictionary(k.Space.getGeneralizedEigenspaces(x.Reflections)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.generalizedSet( ...
                nuga.validations.SpacesAccuracyEvaluator.eigenReflections(p), p.Reflections));
            ops{end + 1} = op('Eigenspaces', 'GetInvariantEigenspaces (reflection product)', {'getInvariantEigenspaces'}, ...
                @(k, x) obj.eigenDictionary(k.Space.getInvariantEigenspaces(x.Reflections)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.generalizedSet( ...
                nuga.validations.SpacesAccuracyEvaluator.eigenReflections(p), p.Reflections));
            ops{end + 1} = op('Eigenspaces', 'GetStandardEigenspaces (dense map)', {'getStandardEigenspaces'}, ...
                @(k, x) obj.eigenDictionary(k.Space.getStandardEigenspaces(x.Dense)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.standardSet( ...
                nuga.validations.SpacesAccuracyEvaluator.eigenDense(p), p.Dense));
            ops{end + 1} = op('Eigenspaces', 'GetInvariantEigenspaces (dense map)', {'getInvariantEigenspaces'}, ...
                @(k, x) obj.eigenDictionary(k.Space.getInvariantEigenspaces(x.Dense)), ...
                @(p) nuga.validations.SpacesAccuracyEvaluator.generalizedSet( ...
                nuga.validations.SpacesAccuracyEvaluator.eigenDense(p), p.Dense));

            % ---- Random draws -----------------------------------------------------------------
            ops{end + 1} = op('Random draws', 'RandomScalar', {'randomScalar'}, @randomScalar, ...
                @(p) nuga.validations.OracleCommon.propertyTruth('grade 0, weight in [−1, 1]'));
            ops{end + 1} = op('Random draws', 'RandomVector', {'randomVector'}, ...
                @(k, x) obj.subspaceDraw(k.Space.randomVector(nuga.validations.OracleCommon.rng(x.Seed), -1.0, 1.0), 1), ...
                @(p) nuga.validations.OracleCommon.propertyTruth('grade 1, orthonormal basis'));
            ops{end + 1} = op('Random draws', 'RandomBivectorSubspace', {'randomBivectorSubspace'}, ...
                @(k, x) obj.subspaceDraw(k.Space.randomBivectorSubspace(nuga.validations.OracleCommon.rng(x.Seed), -1.0, 1.0), 2), ...
                @(p) nuga.validations.OracleCommon.propertyTruth('grade 2, orthonormal basis'));
            ops{end + 1} = op('Random draws', 'RandomHyperplane', {'randomHyperplane'}, ...
                @(k, x) obj.subspaceDraw(k.Space.randomHyperplane(nuga.validations.OracleCommon.rng(x.Seed), -1.0, 1.0), n - 1), ...
                @(p) nuga.validations.OracleCommon.propertyTruth('grade n − 1, orthonormal basis'));
            ops{end + 1} = op('Random draws', 'RandomSubspace', {'randomSubspace'}, ...
                @(k, x) obj.subspaceDraw(k.Space.randomSubspace(x.RandomGrade, nuga.validations.OracleCommon.rng(x.Seed), ...
                -1.0, 1.0), x.RandomGrade), ...
                @(p) nuga.validations.OracleCommon.propertyTruth('requested grade, orthonormal basis'));
            ops{end + 1} = op('Random draws', 'RandomBivector', {'randomBivector'}, @randomBivector, ...
                @(p) nuga.validations.OracleCommon.propertyTruth('skew-symmetric coefficients'));
            ops{end + 1} = op('Random draws', 'RandomBivectorIsometryGeneratorMatrix', ...
                {'randomBivectorIsometryGeneratorMatrix'}, @randomGenerator, ...
                @(p) nuga.validations.OracleCommon.propertyTruth('metric-skew generator'));
            ops{end + 1} = op('Random draws', 'RandomOrthonormalMatrix (seeded)', {'randomOrthonormalMatrix'}, ...
                @(k, x) nuga.validations.ScalarValue(nuga.validations.DD.dd(nuga.validations.SpacesAccuracyEvaluator.isometryDefect( ...
                k, nuga.validations.DDMatrix.fromReal(k.Space.randomOrthonormalMatrix( ...
                nuga.validations.OracleCommon.rng(x.Seed), -1.0, 1.0))))), ...
                @(p) nuga.validations.OracleCommon.propertyTruth('isometry of the metric'));
            ops{end + 1} = op('Random draws', 'RandomOrthonormalMatrix (default source)', {'randomOrthonormalMatrix'}, ...
                @(k, x) nuga.validations.ScalarValue(nuga.validations.DD.dd(nuga.validations.SpacesAccuracyEvaluator.isometryDefect( ...
                k, nuga.validations.DDMatrix.fromReal(k.Space.randomOrthonormalMatrix())))), ...
                @(p) nuga.validations.OracleCommon.propertyTruth('isometry of the metric'));
            ops{end + 1} = op('Random draws', 'RandomSimilitude', {'randomSimilitude'}, @(k, x) randomSimilitude(k, x, n), ...
                @(p) nuga.validations.OracleCommon.propertyTruth( ...
                'isometry of mutually orthogonal non-null normals, requested scale'));

            % ---- Text -------------------------------------------------------------------------
            subscripts = arrayfun(@(i) sprintf('b%d', i), 0:n - 1, 'UniformOutput', false);
            ops{end + 1} = op('Text', 'ToGaText', {'toGaText'}, ...
                @(k, x) nuga.validations.TextValue(char(k.Space.toGaText(x.U, []))), @(p) applies, CONSENSUS);
            ops{end + 1} = op('Text', 'ToGaText (subscripts)', {'toGaText'}, ...
                @(k, x) nuga.validations.TextValue(char(k.Space.toGaText(x.U, subscripts))), @(p) applies, CONSENSUS);
            ops{end + 1} = op('Text', 'ToGaLaTeX', {'toGaLatex'}, ...
                @(k, x) nuga.validations.TextValue(char(k.Space.toGaLatex(x.U, []))), @(p) applies, CONSENSUS);
            ops{end + 1} = op('Text', 'ToGaLaTeX (subscripts)', {'toGaLatex'}, ...
                @(k, x) nuga.validations.TextValue(char(k.Space.toGaLatex(x.U, subscripts))), @(p) applies, CONSENSUS);
            catalog = ops;
        end
    end

    % ================================================================ module functions
    methods (Static)
        function q = gramQuantity(metric, mu, a, sgn)
            %GRAMQUANTITY GramMatchesMetric(A, sign): max over j <= i of |(A'MA)_ij - sign*M_ij| / max(|sign*M_ij|, mu*|a_i|*|a_j|).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            at = a.transpose();
            gram = at * (metric * a);
            k = a.Columns;
            q = 0.0;
            if k == 0
                return;
            end
            norms = nuga.validations.SpacesAccuracyEvaluator.columnNorms(a);
            mk = metric.A(1:k, 1:k);
            difference = double(abs(gram.A - nuga.validations.DD.dd(sgn) * mk));
            target = sgn * double(mk);
            for i = 1:k
                for j = 1:i
                    scale = max(abs(target(i, j)), mu * norms(i) * norms(j));
                    q = max(q, nuga.validations.SpacesAccuracyEvaluator.ratioOrInf(difference(i, j), scale));
                end
            end
        end

        function q = columnGramQuantity(metric, mu, b, pseudo)
            %COLUMNGRAMQUANTITY CheckColumnGram (pseudo or strict): the worst unit-diagonal and off-diagonal defect of B'MB.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            bt = b.transpose();
            gram = bt * (metric * b);
            k = b.Columns;
            q = 0.0;
            if k == 0
                return;
            end
            norms = nuga.validations.SpacesAccuracyEvaluator.columnNorms(b);
            gm = gram.A;
            dg = diag(gm);
            one = nuga.validations.DD.ONE;
            parts = double([abs(abs(dg) - one), abs(dg - one), abs(dg)]);
            offAbs = double(abs(gm));
            for i = 1:k
                sizeSq = mu * norms(i) * norms(i);
                unit = parts(i, 1) / max(1.0, sizeSq);
                if pseudo
                    if sizeSq > 0.0
                        nullRatio = parts(i, 3) / sizeSq;
                    else
                        nullRatio = 0.0;
                    end
                    diagonal = min(nullRatio, unit);
                else
                    diagonal = parts(i, 2) / max(1.0, sizeSq);
                end
                q = max(q, diagonal);
                for j = 1:i - 1
                    scale = mu * norms(i) * norms(j);
                    q = max(q, nuga.validations.SpacesAccuracyEvaluator.ratioOrInf(offAbs(i, j), scale));
                end
            end
        end

        function q = skewQuantity(metric, l)
            %SKEWQUANTITY IsMetricSkewSymmetric: K = M*L, max over i <= j of |K_ij + K_ji| / max|K|.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            k = metric * l;
            scale = k.maxAbs();
            q = 0.0;
            if scale == 0.0
                return;
            end
            km = k.A;
            s = double(abs(km + km.'));
            values = s(triu(true(size(s))));
            q = max([q; values(:) / scale]);
        end

        function [sigma, residual] = similarityFit(metric, a)
            %SIMILARITYFIT sigma = <A'MA, M>_F / |M|_F^2 and the residual |A'MA - sigma*M|_F (DD scalars).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            at = a.transpose();
            gm = at * (metric * a);
            inner = sum(sum(gm.A .* metric.A));
            metricSq = sum(sum(metric.A .* metric.A));
            if logical(metricSq == 0)
                sigma = nuga.validations.DD.ONE;
            else
                sigma = inner / metricSq;
            end
            d = gm - metric.scale(sigma);
            residual = d.frobeniusNorm();
        end

        function q = similarityQuantity(metric, mu, a)
            %SIMILARITYQUANTITY The similarity residual relative to max(|sigma|*|M|_F, mu*|A|_F^2) (+Inf for a zero scale).
            [sigma, residual] = nuga.validations.SpacesAccuracyEvaluator.similarityFit(metric, a);
            normA = a.Norm;
            scale = max(abs(nuga.validations.DD.toDouble(sigma)) * metric.Norm, mu * normA * normA);
            if scale > 0.0
                q = nuga.validations.DD.toDouble(residual) / scale;
            else
                q = Inf;
            end
        end

        function s2 = scaleSquared(p, a)
            %SCALESQUARED EstimateSimilarityScaleSquared: tr(M^-1 * A'MA) / n (DD scalar).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            at = a.transpose();
            inner = at * (p.M * a);
            product = p.Frame.MetricInverse * inner;
            s2 = sum(diag(product.A)) / nuga.validations.DD.dd(p.N);
        end

        function [exists, ambiguous] = realLogarithmExists(eigen)
            %REALLOGARITHMEXISTS Culver's criterion: every negative real eigenvalue needs an even multiplicity (semisimple).
            exists = true;
            ambiguous = false;
            for t = 1:numel(eigen)
                e = eigen{t};
                if nuga.validations.DD.toDouble(real(e.Lam)) >= 0.0
                    continue;
                end
                if e.Ambiguous
                    ambiguous = true;
                    continue;
                end
                if e.IsReal
                    if e.Algebraic ~= e.Geometric
                        ambiguous = true;
                    elseif mod(e.Algebraic, 2) ~= 0
                        exists = false;
                    end
                elseif abs(nuga.validations.DD.toDouble(imag(e.Lam))) <= 1e-8 * nuga.validations.DD.absDouble(e.Lam)
                    ambiguous = true;
                end
            end
        end

        function v = rotorLogTruth(p, coefficients)
            %ROTORLOGTRUTH The rotor logarithm truth: undefined without a real logarithm, otherwise the principal one (or its residual).
            %   coefficients selects the bivector coefficients log(R)*M^-1 instead of the generator log(R).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            eigen = nuga.validations.SpacesAccuracyEvaluator.eigenRotor(p);
            [exists, ambiguous] = nuga.validations.SpacesAccuracyEvaluator.realLogarithmExists(eigen);
            if ~exists
                v = nuga.validations.UndefinedValue('no real logarithm (Culver)', ambiguous);
                return;
            end
            target = [];
            negativeReal = false;
            for t = 1:numel(eigen)
                if eigen{t}.IsReal && nuga.validations.DD.hi(real(eigen{t}.Lam)) < 0.0
                    negativeReal = true;
                    break;
                end
            end
            if ~negativeReal
                lg = nuga.validations.DDMatrix.principalLog(p.Rotor);
                if coefficients
                    target = lg * p.Frame.MetricInverse;
                else
                    target = lg;
                end
            end
            if coefficients
                toGenerator = p.M;
            else
                toGenerator = [];
            end
            v = nuga.validations.LogarithmValue(p.Rotor, target, toGenerator).withDomainAmbiguous(ambiguous);
        end

        function v = euclideanHyperplane(normal, weight)
            %EUCLIDEANHYPERPLANE The unoriented hyperplane blade orthogonal to normal, of weight weight*|normal|.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = normal.Rows;
            q = normal.append(nuga.validations.DDMatrix.identity(n)).orthonormalize();
            basis = q.subColumns(2, n - 1);
            v = nuga.validations.BladeValue.fromBasis(basis, weight * sqrt(nuga.validations.OracleCommon.dot(normal, normal)), true);
        end

        function v = bladeOfSimpleBivector(c)
            %BLADEOFSIMPLEBIVECTOR The 2-blade whose Plucker coordinates are the entries C(i, j), i < j.
            n = c.Rows;
            masks = nuga.validations.OracleKernels.subsets(n, 2);
            rows = zeros(1, numel(masks));
            cols = zeros(1, numel(masks));
            for t = 1:numel(masks)
                idx = nuga.validations.OracleKernels.maskIndices(masks(t));
                rows(t) = idx(1);
                cols(t) = idx(2);
            end
            v = nuga.validations.BladeValue(n, 2, c.A(sub2ind([n, n], rows, cols)));
        end

        function c = kVectorCount(n, k)
            %KVECTORCOUNT n choose k.
            c = nchoosek(n, k);
        end

        function tf = unresolved(e, matrixNorm)
            %UNRESOLVED True when 100*eps*|A| exceeds the eigenvalue match tolerance (the eigenvalue cannot be resolved in doubles).
            tf = 100.0 * nuga.validations.AccuracyEvaluatorBase.EPS * matrixNorm ...
                > nuga.validations.EigenSetValue.MATCH_TOLERANCE * max(1.0, nuga.validations.DD.absDouble(e.Lam));
        end

        function v = standardSet(eigen, matrix)
            %STANDARDSET EigenSetValue of the eigenvalues with their eigenspaces.
            nrm = matrix.Norm;
            entries = cell(1, numel(eigen));
            for t = 1:numel(eigen)
                e = eigen{t};
                entries{t} = nuga.validations.EigenEntry(e.Lam, e.Standard, ...
                    e.Ambiguous || nuga.validations.SpacesAccuracyEvaluator.unresolved(e, nrm));
            end
            v = nuga.validations.EigenSetValue(entries);
        end

        function v = generalizedSet(eigen, matrix)
            %GENERALIZEDSET EigenSetValue of the eigenvalues with their generalized eigenspaces.
            nrm = matrix.Norm;
            entries = cell(1, numel(eigen));
            for t = 1:numel(eigen)
                e = eigen{t};
                entries{t} = nuga.validations.EigenEntry(e.Lam, e.Generalized, ...
                    e.Ambiguous || nuga.validations.SpacesAccuracyEvaluator.unresolved(e, nrm));
            end
            v = nuga.validations.EigenSetValue(entries);
        end

        function tf = fullRankByLibraryRule(p, columns)
            %FULLRANKBYLIBRARYRULE The library's orthonormalisation rule for Subspace(basis, w, false), with a factor-100 margin.
            %   Modified Gram-Schmidt with two passes in DD; every diagonal entry must exceed
            %   100*max(Rank*max(diagonal), Rank).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            k = columns.Columns;
            if k == 0
                tf = true;
                return;
            end
            if k == 1
                tf = columns.Norm > 100.0 * p.Tol.Zero;
                return;
            end
            diagonal = zeros(1, k);
            q = {};
            for j = 1:k
                v = columns.column(j);
                for pass = 1:2
                    for t = 1:numel(q)
                        qt = q{t}.transpose();
                        c = qt * v;
                        v = v - q{t}.scale(c.A(1, 1));
                    end
                end
                nrm = v.frobeniusNorm();
                diagonal(j) = nuga.validations.DD.toDouble(nrm);
                if logical(nrm == 0)
                    tf = false;
                    return;
                end
                q{end + 1} = v / nrm; %#ok<AGROW>
            end
            threshold = max(p.Tol.Rank * max(diagonal), p.Tol.Rank);
            tf = all(diagonal > 100.0 * threshold);
        end

        function s = mapResidual(p, actual, a, b, proper, spanOnly)
            %MAPRESIDUAL Score of a map R: max(isometry defect, fit of R*A to B (span distance when spanOnly)).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if ~isa(actual, 'nuga.validations.MatrixValue')
                s = nuga.validations.Score(Inf, sprintf('unexpected output type %s', nuga.validations.Harness.shortName(actual)));
                return;
            end
            r = actual.Matrix;
            if r.Rows ~= p.N || r.Columns ~= p.N
                s = nuga.validations.Score(Inf, sprintf('shape %d×%d', r.Rows, r.Columns));
                return;
            end
            if ~r.isFinite()
                s = nuga.validations.Score(Inf, 'non-finite result');
                return;
            end
            if proper && nuga.validations.DD.hi(r.determinant()) < 0.0
                s = nuga.validations.Score(Inf, 'improper (det < 0) where a rotation is required');
                return;
            end
            normR = r.Norm;
            rt = r.transpose();
            d = rt * (p.M * r) - p.M;
            isometry = d.Norm / (p.Mu * max(1.0, normR * normR));
            image = r * a;
            if spanOnly
                fit = nuga.validations.DDMatrix.spanDistance(image, b);
            else
                difference = image - b;
                fit = difference.Norm / max(b.Norm, 1e-300);
            end
            s = nuga.validations.Score(max(isometry, fit));
        end
    end

    methods (Static, Hidden)
        function s = powerOfTen(random, maxExponent)
            %POWEROFTEN 10^(maxExponent*(2u - 1)) (Python _power_of_ten).
            s = 10.0 ^ (maxExponent * (2.0 * random.nextDouble() - 1.0));
        end

        function w = weight(random)
            %WEIGHT 0.5 + 1.5u (Python _weight).
            w = 0.5 + 1.5 * random.nextDouble();
        end

        function s = wideScale(random, maxExponent)
            %WIDESCALE 10^(-6 + (maxExponent + 6)*u) (Python _wide_scale).
            s = 10.0 ^ (-6.0 + (maxExponent + 6.0) * random.nextDouble());
        end

        function r = normRatio(frame, vector)
            %NORMRATIO <v, v>_M / |v|^2 of a double vector, in DD, as a double (0 for v = 0) (Python _norm_ratio).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            v = nuga.validations.DDMatrix.fromVector(vector);
            e = nuga.validations.OracleCommon.dot(v, v);
            if logical(e == 0)
                r = 0.0;
            else
                r = nuga.validations.DD.toDouble(nuga.validations.OracleCommon.normSq(frame.Metric, v) / e);
            end
        end

        function x = tune(x0, e, quantity, target)
            %TUNE x0 + delta*e with delta adjusted (at most 8 secant-like steps) until quantity(x) is near target (Python _tune).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            delta = target;
            x = x0 + e.scale(nuga.validations.DD.dd(delta));
            for it = 1:8
                value = quantity(x);
                if ~(value > 0.0) || ~isfinite(value)
                    break;
                end
                ratio = target / value;
                delta = delta * ratio;
                x = x0 + e.scale(nuga.validations.DD.dd(delta));
                if abs(ratio - 1.0) < 1e-3
                    break;
                end
            end
        end

        function result = orthonormal(columns)
            %ORTHONORMAL Two-pass classical Gram-Schmidt in doubles (Python _orthonormal).
            result = double(columns);
            for j = 1:size(result, 2)
                v = result(:, j);
                for pass = 1:2
                    for i = 1:j - 1
                        q = result(:, i);
                        v = v - (q.' * v) * q;
                    end
                end
                result(:, j) = v / norm(v);
            end
        end

        function p = attachEigen(p)
            %ATTACHEIGEN The problem itself (Python _attach_eigen; the eigen-structures are computed on first use).
        end

        function v = bivector(b)
            %BIVECTOR MatrixValue of a bivector's coefficient matrix (Python _bivector).
            v = nuga.validations.OracleCommon.mat(b.CoefficientsMatrix);
        end

        function v = similitudeMap(k, s)
            %SIMILITUDEMAP The similitude's matrix in the contestant's frame: versor of its normals times its scale.
            normals = nuga.validations.DDMatrix.fromReal(double(s.getReflectionVectorsMatrix()));
            n = k.Frame.Metric.Rows;
            v = nuga.validations.MatrixValue(nuga.validations.OracleCommon.versor(k.Frame.Metric, normals, ...
                nuga.validations.DDMatrix.identity(n)).scale(nuga.validations.DD.dd(double(s.ScalingFactor))));
        end

        function x = isometryDefect(k, q)
            %ISOMETRYDEFECT |Q'MQ - M|_F / (mu * max(1, |Q|_F^2)) in the contestant's frame (Python _isometry_defect).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            m = k.Frame.Metric;
            nrm = q.Norm;
            qt = q.transpose();
            d = qt * (m * q) - m;
            x = d.Norm / (k.Frame.MetricEntryScale * max(1.0, nrm * nrm));
        end

        function e = eigenProperty(p, field, key)
            %EIGENPROPERTY EigenOracle.analyze of the problem field, cached under key (Python _eigen_property).
            e = p.cached(key, @() nuga.validations.EigenOracle.analyze(p.(field)));
        end

        function e = eigenReflections(p)
            %EIGENREFLECTIONS Cached eigen-structure of p.Reflections (Python ProblemRecord.eigen_reflections).
            e = nuga.validations.SpacesAccuracyEvaluator.eigenProperty(p, 'Reflections', 'eigen_reflections');
        end

        function e = eigenDense(p)
            %EIGENDENSE Cached eigen-structure of p.Dense (Python ProblemRecord.eigen_dense).
            e = nuga.validations.SpacesAccuracyEvaluator.eigenProperty(p, 'Dense', 'eigen_dense');
        end

        function e = eigenRotor(p)
            %EIGENROTOR Cached eigen-structure of p.Rotor (Python ProblemRecord.eigen_rotor).
            e = nuga.validations.SpacesAccuracyEvaluator.eigenProperty(p, 'Rotor', 'eigen_rotor');
        end

        function norms = columnNorms(a)
            %COLUMNNORMS Row of the Frobenius norms of the columns of a DDMatrix, as doubles (Python a.column(j).norm).
            if a.Columns == 0
                norms = zeros(1, 0);
                return;
            end
            norms = double(sqrt(sum(a.A .^ 2, 1)));
        end

        function r = ratioOrInf(difference, scale)
            %RATIOORINF difference / scale, or +Inf (difference > 0) / 0 when scale <= 0.
            if scale > 0.0
                r = difference / scale;
            elseif difference > 0.0
                r = Inf;
            else
                r = 0.0;
            end
        end
    end
end

% =================================================================== local helpers (catalog)
% Names must not shadow operator functions or builtins (le, plus, diag, dot, ...): local functions take precedence.

function o = op(group, name, covers, invoke, oracle, kind)
    %OP One entry of the operation catalog.
if nargin < 6
    kind = nuga.validations.OperationKind.VALUE;
end
o = nuga.validations.Operation(name, group, covers, invoke, oracle, kind);
end

function v = matOf(m)
    %MATOF Matrix value of a library result.
v = nuga.validations.OracleCommon.mat(m);
end

function v = vecOf(x)
    %VECOF Vector value of a library result.
v = nuga.validations.OracleCommon.vec(x);
end

function v = numOf(x)
    %NUMOF Scalar value of a library result.
v = nuga.validations.OracleCommon.num(x);
end

function v = flagsOf(varargin)
    %FLAGSOF Value made of several flags or numbers that must agree exactly.
v = nuga.validations.OracleCommon.flags(varargin{:});
end

function v = decide(tf)
    %DECIDE Decision value (true or false).
v = nuga.validations.OracleCommon.decision(tf);
end

function s = dotDd(u, v)
    %DOTDD Dot product in quadruple precision.
s = nuga.validations.OracleCommon.dot(u, v);
end

function s = normSqDd(m, v)
    %NORMSQDD Metric squared norm in quadruple precision.
s = nuga.validations.OracleCommon.normSq(m, v);
end

function m = outerDd(a, b)
    %OUTERDD Outer product matrix a*b.' - b*a.' in quadruple precision.
m = nuga.validations.OracleCommon.outerProduct(a, b);
end

function v = bivectorOf(b)
    %BIVECTOROF Matrix value of a library bivector.
v = nuga.validations.SpacesAccuracyEvaluator.bivector(b);
end

function v = similitudeMapOf(k, s)
    %SIMILITUDEMAPOF Matrix value of the map of a library similitude.
v = nuga.validations.SpacesAccuracyEvaluator.similitudeMap(k, s);
end

function v = similaritySigmaOf(k, x)
    %SIMILARITYSIGMAOF The scale returned by getSimilarityMapRatio.
[~, sigma] = k.Space.getSimilarityMapRatio(x.Similarity);
v = numOf(sigma);
end

function v = euclideanSigmaOf(k, x)
    %EUCLIDEANSIGMAOF The scale returned by getEuclideanSimilarityMapRatio.
[~, sigma] = k.Space.getEuclideanSimilarityMapRatio(x.Similarity);
v = numOf(sigma);
end

function d = diagonalOf(m)
% The diagonal of a square DDMatrix as an n x 1 DDMatrix (Python's local diagonal()).
n = m.Rows;
d = nuga.validations.DDMatrix.wrap(m.A(sub2ind([n, n], 1:n, 1:n)).', n, 1);
end

function tf = isDiagonalMetric(m)
% True when every off-diagonal entry is exactly 0 (DD values of doubles: tested on their doubles).
a = m.toReal();
tf = all(a(~eye(size(a))) == 0);
end

% ---- Metric data -----------------------------------------------------------------------------

function v = metricItems(k, ~)
    %METRICITEMS The metric entries read one by one, then the diagonal entries.
n = k.Space.Dimensions;
result = zeros(n, n + 1);
for j = 1:n
    for i = 1:n
        result(i, j) = double(k.Space.metricMatrixItem(i, j));
    end
    result(j, n + 1) = double(k.Space.metricMatrixDiagonalItem(j));
end
v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.fromReal(result));
end

function v = entryFlags(k, ~)
    %ENTRYFLAGS Entry scale, rank, validity and dimensions of a space.
s = k.Space;
base = nuga.validations.OracleCommon.get(s, 'BaseGrassmannSpace');
v = flagsOf(nuga.validations.OracleCommon.get(s, 'MetricEntryScale'), nuga.validations.OracleCommon.get(s, 'MetricRank'), ...
    nuga.validations.OracleCommon.get(s, 'isValid'), s.Dimensions, base.Dimensions);
end

function v = tolerancesFlags(k, ~)
    %TOLERANCESFLAGS The tolerances of a space.
t = k.Space.Tolerances;
v = flagsOf(t.Zero, t.Geometric, t.Equivalence, t.Rank, nuga.validations.OracleCommon.get(k.Space, 'MetricCheckTolerance'));
end

function v = inversePseudoscalarTruth(p)
    %INVERSEPSEUDOSCALARTRUTH Reference value of InversePseudoscalarWeight.
w = nuga.validations.DD.ONE / p.M.determinant();
if any(mod(p.N, 4) == [2, 3])
    v = nuga.validations.ScalarValue(-w);
else
    v = nuga.validations.ScalarValue(w);
end
end

function v = determinantValue(k, ~)
    %DETERMINANTVALUE Metric determinant rebuilt from its sign and logarithm.
d = nuga.validations.OracleCommon.get(k.Space, 'MetricMatrixDeterminant');
sgn = d(1);
logAbs = d(2);
if sgn == 0
    value = 0.0;
elseif sgn > 0
    value = exp(logAbs);
else
    value = -1.0 * exp(logAbs);
end
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(value));
end

function v = determinantInverse(k, ~)
    %DETERMINANTINVERSE Reciprocal of the metric determinant.
d = nuga.validations.OracleCommon.get(k.Space, 'MetricMatrixDeterminant');
v = numOf(1.0 / d(3));
end

function v = getFlags(space, names)
    %GETFLAGS The named logical properties of a space.
values = cell(1, numel(names));
for t = 1:numel(names)
    values{t} = nuga.validations.OracleCommon.get(space, names{t});
end
v = flagsOf(values{:});
end

function v = signatureTruth(p)
    %SIGNATURETRUTH Reference value of Signature flags.
positive = p.Tol.Positive;
negative = p.Tol.Negative;
degenerate = positive + negative < p.N;     % radical directions exist
galilean = degenerate && negative == 0 && all(p.CanonicalDiagonal(1:positive) > 0);
v = flagsOf(degenerate, negative == 0, positive == 0, negative == 0 || positive == 0, negative == 0, negative > 0, ...
    galilean, ~degenerate);                 % pseudo-Euclidean means non-degenerate
end

function v = representationTruth(p)
    %REPRESENTATIONTRUTH Reference value of Representation flags.
isDiag = isDiagonalMetric(p.M);
md = p.M.toReal();
n = p.N;
minkowski = isDiag && n > 0 && md(n, n) == -1.0 && all(diag(md(1:n - 1, 1:n - 1)) == 1.0);
v = flagsOf(isDiag, ~isDiag, isDiag && p.Tol.Negative > 0, minkowski);
end

function v = representationTags(k, ~)
    %REPRESENTATIONTAGS Metric kind and canonical flag of a space.
a = nuga.validations.OracleCommon.get(k.Space, 'MetricMatrixKind');
b = logical(nuga.validations.OracleCommon.get(k.Space, 'IsCanonical'));
v = flagsOf(a == nuga.QuadraticSpaceMetricMatrixKind.DIAGONAL || a == nuga.QuadraticSpaceMetricMatrixKind.EUCLIDEAN, b);
end

function v = sylvesterSpectrum(sylvester)
    %SYLVESTERSPECTRUM Sorted eigenvalues of the metric of a Sylvester space.
metric = double(sylvester.getMetricMatrix());
values = sort(eig((metric + metric.') / 2));
v = nuga.validations.MatrixValue(nuga.validations.OracleCommon.columnDd(values));
end

% ---- Kernels ---------------------------------------------------------------------------------

function v = distanceSquaredTruth(p)
    %DISTANCESQUAREDTRUTH Reference value of DistanceSquared.
d = p.U - p.V;
v = nuga.validations.ScalarValue(normSqDd(p.M, d), p.Mu * d.Norm * d.Norm);
end

function v = gramMatrixTruth(p)
    %GRAMMATRIXTRUTH Reference value of GetMetricGramMatrix.
ct = p.Columns.transpose();
v = nuga.validations.MatrixValue(ct * (p.M * p.Columns), p.Mu * p.Columns.Norm ^ 2);
end

% ---- Bases -----------------------------------------------------------------------------------

function v = basisColumnVectors(k, x)
    %BASISCOLUMNVECTORS Two basis vectors in both orders.
a = double(k.Space.basisColumnVectors(x.Index, x.Index2));
b = double(k.Space.basisColumnVectors(x.Index2, x.Index));
v = nuga.validations.StorageValue([a(:); b(:)]);
end

function v = reciprocalTruth(p, frame)
    %RECIPROCALTRUTH Reference value of GetReciprocalFrame (square frame), GetReciprocalFrame (columns).
ft = frame.transpose();
gram = ft * (p.M * frame);
singular = svd(gram.toReal());
if singular(1) > 0.0
    ratio = singular(end) / singular(1);
else
    ratio = 0.0;
end
if ~(ratio > 100.0 * p.Tol.Rank)
    v = [];
    return;
end
solved = gram.solve(frame.transpose());
v = nuga.validations.MatrixValue(solved.transpose());
end

function v = concatenateTruth(p)
    %CONCATENATETRUTH Reference value of ConcatenateBases.
parts = {};
vectors = {p.U, p.V};
for t = 1:2
    vt = vectors{t};
    nrm = vt.Norm;
    if 1e-2 * p.Tol.Zero <= nrm && nrm <= 1e2 * p.Tol.Zero
        v = [];
        return;
    end
    if nrm > p.Tol.Zero
        parts{end + 1} = vt; %#ok<AGROW>
    end
end
basis = nuga.validations.DDMatrix(p.N, 0);
for t = 1:numel(parts)
    basis = basis.append(parts{t});
end
v = nuga.validations.SpanValue(basis, false);
end

% ---- Decisions -------------------------------------------------------------------------------

function v = gramDecision(p, a, sgn, euclidean)
    %GRAMDECISION Expected decision of IsMetricIsometry, IsIsometryMap, IsAntiIsometryMap and others.
if nargin < 4
    euclidean = false;
end
if euclidean
    q = nuga.validations.SpacesAccuracyEvaluator.gramQuantity(nuga.validations.DDMatrix.identity(p.N), 1.0, a, sgn);
else
    q = nuga.validations.SpacesAccuracyEvaluator.gramQuantity(p.M, p.Mu, a, sgn);
end
v = nuga.validations.DecisionValue(q <= p.Tol.MetricCheck, q, p.Tol.MetricCheck);
end

function v = squareGramDecision(p, a, sgn)
% GramMatchesEuclidean truths: defined for a square basis only (Python's conditional lambda).
if a.Columns == p.N
    v = gramDecision(p, a, sgn, true);
else
    v = [];
end
end

function v = columnDecision(p, b, pseudo, euclidean)
    %COLUMNDECISION Expected decision of CheckColumnEuclideanGram (strict) and related operations.
if euclidean
    q = nuga.validations.SpacesAccuracyEvaluator.columnGramQuantity(nuga.validations.DDMatrix.identity(p.N), 1.0, b, pseudo);
else
    q = nuga.validations.SpacesAccuracyEvaluator.columnGramQuantity(p.M, p.Mu, b, pseudo);
end
v = nuga.validations.DecisionValue(q <= p.Tol.MetricCheck, q, p.Tol.MetricCheck);
end

function v = skewDecision(p)
    %SKEWDECISION Expected decision of IsMetricSkewSymmetric.
q = nuga.validations.SpacesAccuracyEvaluator.skewQuantity(p.M, p.TestSkew);
v = nuga.validations.DecisionValue(q <= p.Tol.Zero, q, p.Tol.Zero);
end

function v = similarityDecision(p)
    %SIMILARITYDECISION Expected decision of IsSimilarityMap.
q = nuga.validations.SpacesAccuracyEvaluator.similarityQuantity(p.M, p.Mu, p.Similarity);
v = nuga.validations.DecisionValue(q <= p.Tol.MetricCheck, q, p.Tol.MetricCheck);
end

function v = oddReflectionTruth(p)
    %ODDREFLECTIONTRUTH Reference value of IsBivectorExp (odd reflection product).
if mod(p.ReflectionCount, 2) == 1 && p.Stratum ~= 1
    v = nuga.validations.DecisionValue(false, Inf, 0.0);
else
    v = [];
end
end

% ---- Similarity fits -------------------------------------------------------------------------

function v = similarityResidualTruth(p)
    %SIMILARITYRESIDUALTRUTH Reference value of GetSimilarityMapRatio (residual).
[~, residual] = nuga.validations.SpacesAccuracyEvaluator.similarityFit(p.M, p.Similarity);
v = nuga.validations.ScalarValue(residual, p.Mu * p.Similarity.Norm ^ 2);
end

function v = similaritySigmaTruth(p)
    %SIMILARITYSIGMATRUTH Reference value of GetSimilarityMapRatio (σ).
sigma = nuga.validations.SpacesAccuracyEvaluator.similarityFit(p.M, p.Similarity);
v = nuga.validations.ScalarValue(sigma);
end

function [sigma, residual] = euclideanFit(a)
    %EUCLIDEANFIT Best scale sigma of A.'*A = sigma*I and the residual of the fit.
at = a.transpose();
gm = at * a;
sigma = a.frobeniusNormSquared() / nuga.validations.DD.dd(a.Columns);
d = gm - nuga.validations.DDMatrix.identity(a.Columns).scale(sigma);
residual = d.frobeniusNorm();
end

function v = euclideanResidualTruth(p)
    %EUCLIDEANRESIDUALTRUTH Reference value of GetEuclideanSimilarityMapRatio (residual).
[~, residual] = euclideanFit(p.Similarity);
v = nuga.validations.ScalarValue(residual, p.Similarity.Norm ^ 2);
end

function v = euclideanSigmaTruth(p)
    %EUCLIDEANSIGMATRUTH Reference value of GetEuclideanSimilarityMapRatio (σ).
sigma = euclideanFit(p.Similarity);
v = nuga.validations.ScalarValue(sigma);
end

function v = scaleTruth(p, a)
    %SCALETRUTH Reference value of EstimateSimilarityScale (similarity), EstimateSimilarityScale (dense map).
s2 = nuga.validations.SpacesAccuracyEvaluator.scaleSquared(p, a);
if nuga.validations.DD.hi(s2) > 0.0
    v = nuga.validations.ScalarValue(sqrt(s2));
    return;
end
v = nuga.validations.ResidualValue(@nanResidual, 'NaN (s² ≤ 0)');
end

function s = nanResidual(actual)
    %NANRESIDUAL Error 0 when the library returned NaN as expected.
if isa(actual, 'nuga.validations.ScalarValue') && isnan(nuga.validations.DD.toDouble(actual.Value))
    s = nuga.validations.Score(0.0);
    return;
end
s = nuga.validations.Score(Inf, 'expected NaN (s² ≤ 0)');
end

% ---- Optimal maps ----------------------------------------------------------------------------

function v = mapTruth(p, a, b, proper, spanOnly, what)
    %MAPTRUTH Reference value of GetOptimalFrameRotationMatrix and related operations.
v = nuga.validations.ResidualValue(@(actual) nuga.validations.SpacesAccuracyEvaluator.mapResidual(p, actual, a, b, ...
    proper, spanOnly), what, nuga.validations.OracleCommon.conditionNumber(a));
end

function v = alignInvoke(k, x, n)
    %ALIGNINVOKE Library value of AlignBases.
[aligned, mp] = k.Space.alignBases(x.Orthogonal, x.Rotor * x.Orthogonal);
aligned = double(aligned);
mp = double(mp);
if ~isequal(size(mp), [n, n]) || ~isequal(size(aligned), [n, n])
    v = nuga.validations.TextValue(sprintf('aligned basis %d×%d, map %d×%d', size(aligned, 1), size(aligned, 2), ...
        size(mp, 1), size(mp, 2)));
    return;
end
v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.fromReal(mp).append(nuga.validations.DDMatrix.fromReal(aligned)));
end

function v = alignTruth(p)
    %ALIGNTRUTH Reference value of AlignBases.
target = nuga.validations.DDMatrix.fromReal(p.Rotor.toReal() * p.Orthogonal.toReal());
v = nuga.validations.ResidualValue(@(actual) alignResidual(p, target, actual), 'alignment fit');
end

function s = alignResidual(p, target, actual)
    %ALIGNRESIDUAL Error of the frames returned by alignBases.
if isa(actual, 'nuga.validations.TextValue')
    s = nuga.validations.Score(Inf, sprintf('unexpected shapes: %s', actual.Text));
    return;
end
if ~isa(actual, 'nuga.validations.MatrixValue') || actual.Matrix.Columns ~= 2 * p.N
    s = nuga.validations.Score(Inf, 'unexpected output');
    return;
end
m = actual.Matrix;
mp = m.subColumns(1, p.N);
aligned = m.subColumns(p.N + 1, p.N);
fit = nuga.validations.SpacesAccuracyEvaluator.mapResidual(p, nuga.validations.MatrixValue(mp), p.Orthogonal, target, ...
    false, false);
consistency = nuga.validations.DDMatrix.relativeDistance(aligned, mp * p.Orthogonal);
if ~isempty(fit.Structural)
    s = fit;
else
    s = nuga.validations.Score(max(fit.Error, consistency));
end
end

function v = validateValid(k, x)
    %VALIDATEVALID validateFramePair must accept two frames of the same shape.
k.Space.validateFramePair(x.SubA, x.SubB);
v = flagsOf(true);
end

function v = validateMismatch(k, x)
    %VALIDATEMISMATCH validateFramePair must reject frames with different column counts.
k.Space.validateFramePair(x.FrameA, x.SubB);
v = flagsOf(true);
end

function v = validateMismatchTruth(p)
    %VALIDATEMISMATCHTRUTH Reference value of ValidateFramePair (column mismatch).
if p.SubB.Columns ~= p.FrameA.Columns
    v = nuga.validations.UndefinedValue('column counts differ');
else
    v = [];
end
end

% ---- Subspace builders -----------------------------------------------------------------------

function v = zeroVectorBlade(dimensions)
    %ZEROVECTORBLADE The zero blade.
v = nuga.validations.BladeValue(dimensions, 0, nuga.validations.DD.ZERO);
end

function v = vectorTruth(p, weight)
    %VECTORTRUTH Reference value of Vector (vector, weight), Vector (coordinates).
nrm = p.U.Norm;
if 1e-2 * p.Tol.Zero <= nrm && nrm <= 1e2 * p.Tol.Zero
    v = [];
    return;
end
if nrm <= p.Tol.Zero
    v = zeroVectorBlade(p.N);
else
    v = nuga.validations.BladeValue.fromBasis(p.U, weight);
end
end

function s = vectorFromCoordinates(space, u)
    %VECTORFROMCOORDINATES Blade made from separate coordinate arguments.
coordinates = num2cell(double(u(:)).');
s = space.vector(coordinates{:});
end

function v = coordinateBlades(dimensions, grades)
    %COORDINATEBLADES Expected coordinate blades of the given grades, in the order of the library.
items = {};
for g = grades(:).'
    masks = nuga.validations.OracleKernels.subsets(dimensions, g);
    for t = 1:numel(masks)
        indices = num2cell(nuga.validations.OracleKernels.maskIndices(masks(t)));
        items{end + 1} = nuga.validations.BladeValue.fromBasis(nuga.validations.OracleCommon.unitColumns(dimensions, ...
            indices{:}), nuga.validations.DD.ONE, true); %#ok<AGROW>
    end
end
v = nuga.validations.BladeListValue(items);
end

function v = builtBlade(p, basis, weight)
    %BUILTBLADE Expected blade of a basis; zero when the library rule finds the columns dependent.
if nuga.validations.SpacesAccuracyEvaluator.fullRankByLibraryRule(p, basis)
    v = nuga.validations.BladeValue.fromBasis(basis, weight);
else
    v = [];
end
end

function v = bivector3dTruth(p)
    %BIVECTOR3DTRUTH Reference value of BivectorSubspace3D (unoriented).
c = p.Coefficients.A;
normal = nuga.validations.DDMatrix.wrap([c(2, 3); -c(1, 3); c(1, 2)], 3, 1);
v = nuga.validations.SpacesAccuracyEvaluator.euclideanHyperplane(normal, nuga.validations.DD.ONE);
end

function v = generalSkewTruth(p)
    %GENERALSKEWTRUTH Reference value of BivectorSubspaceFromMatrix (general skew).
if p.N <= 3
    v = nuga.validations.SpacesAccuracyEvaluator.bladeOfSimpleBivector(p.Coefficients);
else
    v = nuga.validations.UndefinedValue('not a simple bivector');
end
end

function v = assumedOrthonormalTruth(p)
    %ASSUMEDORTHONORMALTRUTH Reference value of Subspace (matrix, assumed orthonormal).
if p.Stratum == 0
    v = nuga.validations.BladeValue.fromBasis(p.TestEuclideanBasis, p.Weight);
else
    v = [];
end
end

function v = hyperplaneTruth(p)
    %HYPERPLANETRUTH Reference value of HyperplaneFromEuclideanNormal (unoriented).
nrm = p.EuclideanNormal.Norm;
if 1e-2 * p.Tol.Zero <= nrm && nrm <= 1e2 * p.Tol.Zero
    v = [];
    return;
end
if nrm < p.Tol.Zero
    count = nuga.validations.SpacesAccuracyEvaluator.kVectorCount(p.N, p.N - 1);
    v = nuga.validations.BladeValue(p.N, p.N - 1, repmat(nuga.validations.DD.ZERO, count, 1));
    return;
end
v = nuga.validations.SpacesAccuracyEvaluator.euclideanHyperplane(p.EuclideanNormal, p.Weight);
end

% ---- Bivector builders -----------------------------------------------------------------------

function v = zeroBivector(k, ~)
    %ZEROBIVECTOR Coefficients of the zero bivector without negative zeros.
c = double(k.Space.zeroBivector().CoefficientsMatrix);
c = c(:);
c(c == 0.0) = 0.0;     % clears negative zeros (np.where(c == 0.0, 0.0, c))
v = nuga.validations.StorageValue(c);
end

function v = bivectorFromSubspaceTruth(p)
    %BIVECTORFROMSUBSPACETRUTH Reference value of BivectorFromSubspace.
if nuga.validations.SpacesAccuracyEvaluator.fullRankByLibraryRule(p, p.U.append(p.V))
    v = nuga.validations.MatrixValue(outerDd(p.U, p.V), p.U.Norm * p.V.Norm);
else
    v = [];
end
end

function v = subspaceSumInvoke(k, x)
    %SUBSPACESUMINVOKE Library value of BivectorFromSubspaceSum.
first = k.Space.bivectorSubspace(x.U, x.V, 1.0);
second = k.Space.bivectorSubspace(x.PlaneU, x.PlaneV, 1.0);
v = bivectorOf(k.Space.bivectorFromSubspaceSum({first, second}));
end

function v = subspaceSumTruth(p)
    %SUBSPACESUMTRUTH Reference value of BivectorFromSubspaceSum.
if nuga.validations.SpacesAccuracyEvaluator.fullRankByLibraryRule(p, p.U.append(p.V)) ...
        && nuga.validations.SpacesAccuracyEvaluator.fullRankByLibraryRule(p, p.PlaneU.append(p.PlaneV))
    v = nuga.validations.MatrixValue(outerDd(p.U, p.V) + outerDd(p.PlaneU, p.PlaneV), ...
        p.U.Norm * p.V.Norm + p.PlaneU.Norm * p.PlaneV.Norm);
else
    v = [];
end
end

% ---- Similitude builders ---------------------------------------------------------------------

function v = similitudeTruth(p, normals, scale)
    %SIMILITUDETRUTH Reference value of Similitude.
threshold = p.Tol.Zero * p.Mu;
ambiguous = false;
for j = 1:normals.Columns
    c = normals.column(j);
    e = dotDd(c, c);
    if logical(e == 0)
        ratio = 0.0;
    else
        ratio = abs(nuga.validations.DD.toDouble(normSqDd(p.M, c) / e));
    end
    if 1e-2 * threshold <= ratio && ratio <= 1e2 * threshold
        ambiguous = true;
    end
    if ~(ratio > threshold)
        v = nuga.validations.UndefinedValue('a normal is zero or null', ambiguous);
        return;
    end
end
v = nuga.validations.MatrixValue(nuga.validations.OracleCommon.versor(p.M, normals, ...
    nuga.validations.DDMatrix.identity(p.N)).scale(scale)).withDomainAmbiguous(ambiguous);
end

function v = fromIsometryTruth(p)
    %FROMISOMETRYTRUTH Reference value of SimilitudeFromIsometryMatrix.
if p.Tol.Negative == 0
    quantity = nuga.validations.SpacesAccuracyEvaluator.gramQuantity(nuga.validations.DDMatrix.identity(p.N), 1.0, ...
        p.Reflections, +1.0);
else
    quantity = nuga.validations.SpacesAccuracyEvaluator.gramQuantity(p.M, p.Mu, p.Reflections, +1.0);
end
if quantity > 1e2 * p.Tol.MetricCheck
    v = nuga.validations.UndefinedValue('not a metric isometry of this space');
    return;
end
v = nuga.validations.MatrixValue(p.Reflections.scale(p.Scale)).withDomainAmbiguous(quantity >= 1e-2 * p.Tol.MetricCheck);
end

function v = fromSimilarityTruth(p)
    %FROMSIMILARITYTRUTH Reference value of SimilitudeFromSimilarityMatrix.
if p.Stratum == 1
    v = [];
else
    v = nuga.validations.MatrixValue(p.Similarity);
end
end

% ---- Random draws ----------------------------------------------------------------------------

function v = randomScalar(k, x)
    %RANDOMSCALAR Checks a random scalar blade: grade 0 and weight in range.
s = k.Space.randomScalar(nuga.validations.OracleCommon.rng(x.Seed), -1.0, 1.0);
if s.SubspaceDimensions == 0 && abs(s.Weight) <= 1.0
    v = nuga.validations.ScalarValue(0.0);
else
    v = nuga.validations.ScalarValue(Inf);
end
end

function v = randomBivector(k, x)
    %RANDOMBIVECTOR Checks the range and the skew symmetry of a random bivector.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
c = nuga.validations.DDMatrix.fromReal(k.Space.randomBivector(nuga.validations.OracleCommon.rng(x.Seed), -1.0, 1.0).CoefficientsMatrix);
nrm = c.Norm;
if nrm > 0.0
    s = c + c.transpose();
    value = s.Norm / nrm;
else
    value = 0.0;
end
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(value));
end

function v = randomGenerator(k, x)
    %RANDOMGENERATOR Checks that a random generator is metric-skew.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
l = nuga.validations.DDMatrix.fromReal(k.Space.randomBivectorIsometryGeneratorMatrix(nuga.validations.OracleCommon.rng(x.Seed), ...
    -1.0, 1.0));
m = k.Frame.Metric;
nrm = l.Norm;
if nrm > 0.0
    lt = l.transpose();
    s = m * l + lt * m;
    value = s.Norm / (k.Frame.MetricEntryScale * nrm);
else
    value = 0.0;
end
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(value));
end

function v = randomSimilitude(k, x, n)
    %RANDOMSIMILITUDE Checks the normals and the scale of a random similitude.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
s = k.Space.randomSimilitude(nuga.validations.OracleCommon.rng(x.Seed), x.RandomReflections, x.Scale);
normals = nuga.validations.DDMatrix.fromReal(double(s.getReflectionVectorsMatrix()));
if normals.Columns ~= x.RandomReflections
    v = nuga.validations.ScalarValue(Inf);
    return;
end
m = k.Frame.Metric;
isometry = nuga.validations.OracleCommon.versor(m, normals, nuga.validations.DDMatrix.identity(n));
scale = nuga.validations.DD.dd(double(s.ScalingFactor));
target = nuga.validations.DD.dd(x.Scale);
defect = nuga.validations.SpacesAccuracyEvaluator.isometryDefect(k, isometry) ...
    + nuga.validations.DD.toDouble(abs((scale - target) / target));
for j = 1:normals.Columns
    for i = 1:j - 1
        a = normals.column(i);
        b = normals.column(j);
        sz = sqrt(abs(nuga.validations.DD.toDouble(normSqDd(m, a)) * nuga.validations.DD.toDouble(normSqDd(m, b))));
        defect = max(defect, nuga.validations.DD.toDouble(abs(dotDd(a, m * b))) / max(sz, 1e-300));
    end
end
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(defect));
end
