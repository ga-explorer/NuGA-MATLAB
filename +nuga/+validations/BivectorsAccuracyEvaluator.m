classdef BivectorsAccuracyEvaluator < nuga.validations.AccuracyEvaluatorBase
    %BIVECTORSACCURACYEVALUATOR Oracle accuracy evaluator for the shared bivector API (port of validations/bivectors_oracle.py).
    %   Port of Bivectors/BivectorsAccuracyEvaluator.cs. WittBivector, SylvesterBivector and
    %   CanonicalBivector are contestants on equal terms, joined by EuclideanBivector when the
    %   metric is Euclidean, each scored against a double-double oracle (vpa,
    %   nuga.validations.DD) that evaluates the defining formula of every operation:
    %   invariants (-1/2*tr(L1*L2), the Pfaffian and determinant, the quad-blade norm), the
    %   generator L = C*M and the 2-form M*C*M, the commutator and the fourth-order BCH
    %   formula, arithmetic, generator actions and contractions, the M-orthogonal projector onto
    %   the support and the support solve, reflections and congruence maps X*C*X', exp(t*L)*v
    %   (Taylor/Pade and the Arnoldi approximation of the requested Krylov dimension), rotor
    %   matrices and the Cayley transform, Slerp, and blade decompositions by the coefficient
    %   matrix they reconstruct.
    %
    %   Needs the Symbolic Math Toolbox (the oracle); the nuga library never does.
    %
    %   e = nuga.validations.BivectorsAccuracyEvaluator(wittSpace, spaceName = '', trials = 200, seed = 42)
    %   e.run()                     % prints the report through e.Out
    %   e.failures()                % struct array (Operation, Contestant, Summary)
    %   e.replayTrial(name, trial)  % trial is 0-based, as in the report
    %   evaluators = nuga.validations.BivectorsAccuracyEvaluator.runFullBenchmarks(trials, seed, minDim, maxDim)
    %   bad = nuga.validations.BivectorsAccuracyEvaluator.cli('Trials', 50, 'Min', 2, 'Max', 6)
    %
    %   Not ported, because the API has no counterpart: the caller-supplied workspace,
    %   output-buffer, aliased-buffer and span overloads, AsSparseSkewSymmetric, and the "Krylov
    %   workspace too small" row (as in Python).
    %
    %   Problem fields (ProblemRecord, Python names in parentheses): Stratum, A, B, E, SmallA
    %   (small_a), SmallB (small_b), V, Normal, Support, Map, SubBasis (sub_basis), SubWeight
    %   (sub_weight), Scalar, Interpolation, Exponent, Krylov. Index data (EnumerateIndexed) is
    %   1-based in both the truth and the actual values.

    properties (Constant)
        STRATA = {'generic', 'structured', 'wide-range'}
    end

    properties (Constant, Hidden)
        KINDS = struct('Stratum', 'fixed', 'A', 'skew', 'B', 'skew', 'E', 'skew', 'SmallA', 'skew', ...
            'SmallB', 'skew', 'V', 'columns', 'Normal', 'columns', 'Support', 'columns', 'Map', 'map', ...
            'SubBasis', 'columns', 'SubWeight', 'scalar', 'Scalar', 'scalar', 'Interpolation', 'fixed', ...
            'Exponent', 'scalar', 'Krylov', 'fixed')    % Python _KINDS
        VECTORS = {'V', 'Normal', 'Support'}           % Python _VECTORS
    end

    properties (SetAccess = protected)
        WittSpace
        CanonicalSpace
        SylvesterSpace
        EuclideanSpace = []     % [] unless the metric is Euclidean
        WittFrame
        CanonicalFrame
        StartupNotes = {}
        ForeignBivector         % a bivector of dimension n + 1 (wrong-dimension rows)
    end

    properties (Dependent)
        IsEuclidean
        IsIndefinite
    end

    properties (Hidden, SetAccess = protected)
        DiagInternal            % diagonal of the canonical metric (Python _diag)
        Tol                     % nuga.validations.BivectorTolerances (Python _tol)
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
            %   csvPath = [], out = print): the run_full_benchmarks of SpacesAccuracyEvaluator
            %   (bivectors_oracle.py has none; see AccuracyEvaluatorBase.runOracleBenchmarks).
            if nargin < 1 || isempty(trials), trials = 200; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 7; end
            if nargin < 5, csvPath = []; end
            if nargin < 6, out = []; end
            evaluators = nuga.validations.AccuracyEvaluatorBase.runOracleBenchmarks( ...
                'nuga.validations.BivectorsAccuracyEvaluator', trials, seed, minDimensions, maxDimensions, csvPath, out);
        end

        function bad = cli(varargin)
            %CLI python -m nuga.validations bivectors-oracle: name-value 'Trials' (1000), 'Seed' (42), 'Min' (2), 'Max' (8).
            %   Prints 'bivectors-oracle: N unexpected failures' and returns N (see
            %   AccuracyEvaluatorBase.oracleCli).
            bad = nuga.validations.AccuracyEvaluatorBase.oracleCli('nuga.validations.BivectorsAccuracyEvaluator', ...
                'bivectors-oracle', varargin{:});
        end
    end

    methods
        function obj = BivectorsAccuracyEvaluator(wittSpace, spaceName, trials, seed)
            %BIVECTORSACCURACYEVALUATOR BivectorsAccuracyEvaluator(wittSpace, spaceName = '', trials = 200, seed = 42).
            if nargin < 2 || isempty(spaceName), spaceName = ''; end
            if nargin < 3 || isempty(trials), trials = 200; end
            if nargin < 4 || isempty(seed), seed = 42; end
            obj@nuga.validations.AccuracyEvaluatorBase('Bivectors', ...
                nuga.validations.OracleCommon.configurationNameOf(wittSpace, spaceName), wittSpace.Dimensions, trials, seed);
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            obj.WittSpace = wittSpace;
            obj.CanonicalSpace = wittSpace.toCanonicalSpace();
            obj.SylvesterSpace = wittSpace.toSylvesterSpace();
            n = obj.Dimensions;
            identity = eye(n);
            wittMetric = nuga.validations.DDMatrix.fromReal(wittSpace.getMetricWeightedColumnVectors(identity));
            canonicalD = double(obj.CanonicalSpace.getMetricWeightedColumnVectors(identity));
            canonicalMetric = nuga.validations.DDMatrix.fromReal(canonicalD);
            hadamard = nuga.validations.OracleCommon.exactHadamard(double(wittSpace.getHadamardMatrix()));
            obj.WittFrame = nuga.validations.OracleFrame('Witt', wittMetric, nuga.validations.DDMatrix.identity(n));
            obj.CanonicalFrame = nuga.validations.OracleFrame('canonical', canonicalMetric, hadamard);
            obj.StartupNotes = {};
            d = nuga.validations.DDMatrix.relativeDistance(hadamard.transpose() * wittMetric * hadamard, canonicalMetric);
            if d > 1e-28
                obj.StartupNotes{end + 1} = sprintf('[%s] warning: Hᵀ·M_W·H differs from M_C by %.3E.', ...
                    obj.ConfigurationName, d);
            end
            sylvesterMetric = nuga.validations.DDMatrix.fromReal(obj.SylvesterSpace.getMetricWeightedColumnVectors(identity));
            d = nuga.validations.DDMatrix.relativeDistance(sylvesterMetric, wittMetric);
            if d > 0.0
                obj.StartupNotes{end + 1} = sprintf(['[%s] note: the Sylvester metric differs from the Witt metric by ', ...
                    '%.3E (relative); this rounding is charged to Sylvester''s algorithmic error.'], obj.ConfigurationName, d);
            end
            obj.DiagInternal = diag(canonicalD);
            t = wittSpace.Tolerances;
            obj.Tol = nuga.validations.BivectorTolerances(t.Zero, t.Geometric, t.Equivalence, t.Rank, ...
                logical(nuga.validations.OracleCommon.get(wittSpace, 'IsPseudoEuclidean')));
            foreign = zeros(n + 1, n + 1);
            for i = 1:n
                foreign(i, i + 1) = 1.0;
                foreign(i + 1, i) = -1.0;
            end
            obj.ForeignBivector = nuga.WittQuadraticSpace.euclidean(n + 1).bivectorFromCoefficientsMatrix(foreign);
            if obj.IsEuclidean
                obj.EuclideanSpace = wittSpace.toEuclideanSpace();
            else
                obj.EuclideanSpace = [];
            end
            obj.ContestantList = {
                nuga.validations.Contestant('Witt', 'W', obj.WittFrame, wittSpace), ...
                nuga.validations.Contestant('Sylvester', 'S', obj.WittFrame, obj.SylvesterSpace), ...
                nuga.validations.Contestant('Canonical', 'C', obj.CanonicalFrame, obj.CanonicalSpace)};
            if ~isempty(obj.EuclideanSpace)
                d = nuga.validations.DDMatrix.relativeDistance(wittMetric, nuga.validations.DDMatrix.identity(n));
                frame = obj.WittFrame;
                if d > 1e-28
                    obj.StartupNotes{end + 1} = sprintf(['[%s] note: the Witt metric of the definite space differs from ', ...
                        'the identity by %.3E (relative); the Euclidean contestant uses the canonical frame instead.'], ...
                        obj.ConfigurationName, d);
                    frame = obj.CanonicalFrame;
                end
                obj.ContestantList{end + 1} = nuga.validations.Contestant('Euclidean', 'E', frame, obj.EuclideanSpace);
            end
            obj.CatalogList = obj.buildCatalog();
        end

        function tf = get.IsEuclidean(obj)
            tf = all(obj.DiagInternal > 0.0);
        end

        function tf = get.IsIndefinite(obj)
            tf = any(obj.DiagInternal > 0.0) && any(obj.DiagInternal < 0.0);
        end

        function run(obj)
            %RUN Print the startup notes, then run the trials and print the report.
            for k = 1:numel(obj.StartupNotes)
                obj.Out(obj.StartupNotes{k});
            end
            run@nuga.validations.AccuracyEvaluatorBase(obj);
        end

        % ------------------------------------------------------------ generation

        function x = generate(obj, random, home, stratum)
            %GENERATE The trial input in the home frame for stratum 0 (generic), 1 (structured) or 2 (wide-range).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = obj.Dimensions;
            m = home.Metric;
            if stratum == 2
                wide = obj.wideScale(random, 20.0);
            else
                wide = 1.0;
            end
            if stratum == 1
                kase = random.next(4);
                switch kase
                    case 0
                        a = obj.simpleBlade(random, obj.signedWeight(random));
                    case 1
                        a = nuga.validations.DDMatrix(n, n);
                    case 2
                        if obj.IsIndefinite
                            a = obj.nullBlade(random, home);
                        else
                            a = obj.simpleBlade(random, obj.signedWeight(random));
                        end
                    otherwise
                        a = obj.rankDeficient(random);
                end
                e = obj.simpleBlade(random, obj.signedWeight(random));
            elseif stratum == 2
                a = obj.randomSkew(random, wide);
                e = obj.randomSkew(random, 10.0 ^ (-8.0 * random.nextDouble()) / sqrt(n));
            else
                a = obj.randomSkew(random, 1.0);
                e = obj.randomSkew(random, 1.0 / sqrt(n));
            end
            if stratum == 2
                b = obj.randomSkew(random, wide);
            else
                b = obj.randomSkew(random, 1.0);
            end
            if stratum == 1
                smallA = obj.simpleBlade(random, 0.05 * obj.signedWeight(random));
            else
                smallA = obj.randomSkew(random, 0.05);
            end
            smallB = obj.randomSkew(random, 0.05);
            v = nuga.validations.DDMatrix.fromVector(obj.uniform(random));
            if stratum == 2
                v = v.scale(nuga.validations.DD.dd(obj.wideScale(random, 60.0)));
            end
            support = a * (m * nuga.validations.DDMatrix.fromVector(obj.uniform(random)));
            subGrade = random.next(n + 1);
            if subGrade == 0
                subBasis = zeros(n, 0);
            else
                subBasis = nuga.validations.BivectorsAccuracyEvaluator.orthonormal(obj.uniformMatrix(random, subGrade));
            end
            skew = @(z) nuga.validations.OracleCommon.skewReal(z.toReal());
            values = struct();
            values.Stratum = stratum;
            values.A = skew(a);
            values.B = skew(b);
            values.E = skew(e);
            values.SmallA = skew(smallA);
            values.SmallB = skew(smallB);
            values.V = v.toRealVector();
            values.Normal = obj.genericVector(random, home, 0).toRealVector();
            values.Support = support.toRealVector();
            values.Map = obj.uniformMatrix(random, n);
            values.SubBasis = subBasis;
            values.SubWeight = obj.signedWeight(random);
            if stratum == 2
                values.Scalar = obj.signedWideScale(random, 20.0);
            else
                values.Scalar = obj.signedWeight(random);
            end
            values.Interpolation = random.nextDouble();
            values.Exponent = 2.0 * random.nextDouble() - 1.0;
            values.Krylov = 1 + random.next(n);
            x = nuga.validations.ProblemRecord(nuga.validations.BivectorsAccuracyEvaluator.KINDS, values, [], [], ...
                nuga.validations.BivectorsAccuracyEvaluator.VECTORS);
        end

        function p = toProblem(obj, x, frame)
            %TOPROBLEM x.toProblem(frame, Tol).
            p = x.toProblem(frame, obj.Tol);
        end

        function p = transport(~, p, source, target)
            %TRANSPORT p.transport(source, target).
            p = p.transport(source, target);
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
            s = nuga.validations.BivectorsAccuracyEvaluator.STRATA;
        end

        function c = catalogImpl(obj)
            %CATALOGIMPL The operation catalog (property Catalog).
            c = obj.CatalogList;
        end

        function t = coveredApiTypesImpl(~)
            %COVEREDAPITYPESIMPL Classes whose public methods the API coverage report counts.
            t = {'nuga.QuadraticBivector'};
        end

        % ------------------------------------------------------------ generation helpers

        function u = uniform(obj, random)
            %UNIFORM n x 1 vector of 2u - 1 draws.
            u = zeros(obj.Dimensions, 1);
            for i = 1:obj.Dimensions
                u(i) = 2.0 * random.nextDouble() - 1.0;
            end
        end

        function m = uniformMatrix(obj, random, columns)
            %UNIFORMMATRIX n x columns matrix of uniform columns, drawn column by column.
            m = zeros(obj.Dimensions, columns);
            for j = 1:columns
                m(:, j) = obj.uniform(random);
            end
        end

        function s = signedWideScale(obj, random, maxExponent)
            %SIGNEDWIDESCALE +-wideScale (sign drawn first).
            if random.next(2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            s = sgn * obj.wideScale(random, maxExponent);
        end

        function c = randomSkew(obj, random, scale)
            %RANDOMSKEW DDMatrix of the exactly skew part of a uniform matrix times scale.
            c = nuga.validations.DDMatrix.fromReal(nuga.validations.OracleCommon.skewReal( ...
                obj.uniformMatrix(random, obj.Dimensions) * scale));
        end

        function c = simpleBlade(obj, random, weight)
            %SIMPLEBLADE weight * (q1 ^ q2) for two orthonormal random vectors.
            q = nuga.validations.DDMatrix.fromReal(nuga.validations.BivectorsAccuracyEvaluator.orthonormal( ...
                obj.uniformMatrix(random, 2)));
            c = nuga.validations.BivectorsAccuracyEvaluator.wedge(q.column(1), q.column(2)).scale( ...
                nuga.validations.DD.dd(weight));
        end

        function v = genericVector(obj, random, frame, sgn)
            %GENERICVECTOR A uniform vector with |<v, v>| / |v|^2 >= 0.1 and the requested sign (0: any).
            for attempt = 1:5000
                v = nuga.validations.DDMatrix.fromVector(obj.uniform(random));
                ratio = nuga.validations.BivectorsAccuracyEvaluator.normRatio(frame, v);
                if sgn ~= 0 && sign(ratio) ~= sgn
                    continue;
                end
                if abs(ratio) >= 0.1
                    return;
                end
            end
            error('nuga:RuntimeError', 'Could not draw a generic vector.');
        end

        function c = nullBlade(obj, random, frame)
            %NULLBLADE u ^ v with u null and v orthogonal to u (an indefinite metric only).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            m = frame.Metric;
            a = obj.genericVector(random, frame, +1);
            b = obj.genericVector(random, frame, -1);
            qa = nuga.validations.OracleCommon.normSq(m, a);
            qb = nuga.validations.OracleCommon.normSq(m, b);
            ab = a.transpose() * (m * b);
            cc = ab.A(1, 1);
            t = (-cc + sqrt(cc * cc - qa * qb)) / qb;
            u = a + b.scale(t);
            r = nuga.validations.DDMatrix.fromVector(obj.uniform(random));
            s = nuga.validations.DDMatrix.fromVector(obj.uniform(random));
            mu = m * u;
            mr = mu.transpose() * r;
            ms = mu.transpose() * s;
            v = r - s.scale(mr.A(1, 1) / ms.A(1, 1));
            c = nuga.validations.BivectorsAccuracyEvaluator.wedge(u, v);
        end

        function c = rankDeficient(obj, random)
            %RANKDEFICIENT A sum of n/2 - 1 weighted orthogonal planes (a simple blade when n < 4).
            n = obj.Dimensions;
            planes = floor(n / 2) - 1;
            if planes < 1
                c = obj.simpleBlade(random, obj.signedWeight(random));
                return;
            end
            q = nuga.validations.DDMatrix.fromReal(nuga.validations.BivectorsAccuracyEvaluator.orthonormal( ...
                obj.uniformMatrix(random, 2 * planes)));
            c = nuga.validations.DDMatrix(n, n);
            for k = 1:planes
                c = c + nuga.validations.BivectorsAccuracyEvaluator.wedge(q.column(2 * k - 1), q.column(2 * k)).scale( ...
                    nuga.validations.DD.dd(k * obj.signedWeight(random)));
            end
        end

        % ------------------------------------------------------------ invocation helpers

        function v = reconstruction(obj, blades)
            %RECONSTRUCTION The coefficient matrix sum of w * (q1 ^ q2) over 2-blades (NaN when a blade is not a plane).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = obj.Dimensions;
            total = nuga.validations.DDMatrix(n, n);
            for k = 1:numel(blades)
                b = blades{k};
                if b.SubspaceDimensions ~= 2
                    v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.wrap(nuga.validations.DD.dd(nan(n, n)), n, n));
                    return;
                end
                q = nuga.validations.DDMatrix.fromReal(double(b.getBasisMatrix()));
                total = total + nuga.validations.BivectorsAccuracyEvaluator.wedge(q.column(1), q.column(2)).scale( ...
                    nuga.validations.DD.dd(double(b.Weight)));
            end
            v = nuga.validations.MatrixValue(total);
        end

        function catalog = buildCatalog(obj)
            %BUILDCATALOG The operations (a port of one long C# method; order as in Python).
            n = obj.Dimensions;
            DECISION = nuga.validations.OperationKind.DECISION;
            CONSISTENCY = nuga.validations.OperationKind.CONSISTENCY;
            ops = {};

            % ---- Data and storage ------------------------------------------------------------
            ops{end + 1} = op('Data', 'Dimensions, grade, base space and tolerances', {'Dimensions', 'BaseSpace', 'Tolerances'}, ...
                @dataFlags, ...
                @(p) nuga.validations.OracleCommon.flags(p.N, 2, p.N, p.Tol.Zero, p.Tol.Geometric, p.Tol.Equivalence, p.Tol.Rank), ...
                CONSISTENCY);
            ops{end + 1} = op('Data', 'CoefficientsMatrix', {'CoefficientsMatrix'}, @(k, x) coeffs(bv(k, x.A)), ...
                @(p) nuga.validations.MatrixValue(p.A));
            ops{end + 1} = op('Data', 'Exact skew storage of CoefficientsMatrix', {'CoefficientsMatrix'}, @skewStorage, ...
                @(p) nuga.validations.OracleCommon.flags(0), CONSISTENCY);
            ops{end + 1} = op('Data', 'EnumerateIndexed', {'enumerateIndexed'}, @enumerateActual, @enumerateTruth, CONSISTENCY);
            ops{end + 1} = op('Data', 'IsSimpleBlade', {'isSimpleBlade'}, ...
                @(k, x) nuga.validations.OracleCommon.decision(bv(k, x.A).isSimpleBlade()), @simpleDecision, DECISION);

            % ---- Invariants ------------------------------------------------------------------
            ops{end + 1} = op('Invariants', 'NormSquared', {'normSquared'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).normSquared()), ...
                @(p) nuga.validations.ScalarValue(innerL(genA(p), genA(p)), 0.5 * lNorm(p, p.A) ^ 2));
            ops{end + 1} = op('Invariants', 'Magnitude', {'magnitude'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).magnitude()), ...
                @(p) nuga.validations.ScalarValue(sqrt(abs(innerL(genA(p), genA(p))))));
            ops{end + 1} = op('Invariants', 'QuadBladeNormSquared', {'quadBladeNormSquared'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).quadBladeNormSquared()), @quadTruth);
            ops{end + 1} = op('Invariants', 'Pfaffian (scaled by (‖C‖/√n)^(n/2))', {'pfaffian'}, ...
                @(k, x) nuga.validations.BivectorsAccuracyEvaluator.scaledInvariant(pfaffianData(bv(k, x.A)), ...
                0.5 * n * nuga.validations.BivectorsAccuracyEvaluator.logUnitScale(x.A)), ...
                @(p) nuga.validations.BivectorsAccuracyEvaluator.scaledTruth( ...
                nuga.validations.BivectorsAccuracyEvaluator.pfaffian(p.A), ...
                0.5 * p.N * nuga.validations.BivectorsAccuracyEvaluator.logUnitScale(p.A.toReal())));
            ops{end + 1} = op('Invariants', 'Determinant (scaled by (‖C‖/√n)^n)', {'determinant'}, ...
                @(k, x) nuga.validations.BivectorsAccuracyEvaluator.scaledInvariant(determinantData(bv(k, x.A)), ...
                n * nuga.validations.BivectorsAccuracyEvaluator.logUnitScale(x.A)), ...
                @(p) nuga.validations.BivectorsAccuracyEvaluator.scaledTruth(p.A.determinant(), ...
                p.N * nuga.validations.BivectorsAccuracyEvaluator.logUnitScale(p.A.toReal())));
            ops{end + 1} = op('Invariants', 'InnerProduct', {'innerProduct'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).innerProduct(bv(k, x.B))), ...
                @(p) nuga.validations.ScalarValue(innerL(genA(p), genB(p)), 0.5 * lNorm(p, p.A) * lNorm(p, p.B)));
            ops{end + 1} = op('Invariants', 'MetricDistanceTo', {'metricDistanceTo'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).metricDistanceTo(bv(k, x.B))), @metricDistance);
            ops{end + 1} = op('Invariants', 'EuclideanDistanceTo', {'euclideanDistanceTo'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).euclideanDistanceTo(bv(k, x.B))), @euclideanDistance);
            ops{end + 1} = op('Invariants', 'GetDistanceTo', {'getDistanceTo'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).getDistanceTo(bv(k, x.B))), @euclideanDistance);
            foreignBivector = obj.ForeignBivector;
            ops{end + 1} = op('Invariants', 'EuclideanDistanceTo (wrong dimension)', {'euclideanDistanceTo'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).euclideanDistanceTo(foreignBivector)), ...
                @(p) nuga.validations.UndefinedValue('dimension mismatch'));
            ops{end + 1} = op('Invariants', 'KillingForm', {'killingForm'}, ...
                @(k, x) nuga.validations.OracleCommon.num(bv(k, x.A).killingForm(bv(k, x.B))), @killingTruth);

            % ---- Lie algebra -----------------------------------------------------------------
            ops{end + 1} = op('Algebra', 'GetIsometryGeneratorMatrix', {'getIsometryGeneratorMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(bv(k, x.A).getIsometryGeneratorMatrix()), ...
                @(p) nuga.validations.MatrixValue(genA(p), lNorm(p, p.A)));
            ops{end + 1} = op('Algebra', 'Get2FormMatrix', {'get2formMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(bv(k, x.A).get2formMatrix()), ...
                @(p) nuga.validations.MatrixValue(p.M * genA(p), p.Mu * lNorm(p, p.A)));
            ops{end + 1} = op('Algebra', 'Commutator', {'commutator'}, @(k, x) coeffs(bv(k, x.A).commutator(bv(k, x.B))), ...
                @bracketTruth);
            ops{end + 1} = op('Algebra', 'AdjointAction', {'adjointAction'}, ...
                @(k, x) coeffs(bv(k, x.A).adjointAction(bv(k, x.B))), @bracketTruth);
            ops{end + 1} = op('Algebra', 'BchCombinator', {'bchCombinator'}, ...
                @(k, x) coeffs(bv(k, x.A).bchCombinator(bv(k, x.B))), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.BivectorsAccuracyEvaluator.bch(p.M, p.A, p.B)));
            ops{end + 1} = op('Algebra', 'Commutator (null operand)', {'commutator'}, ...
                @(k, x) coeffs(bv(k, x.A).commutator([])), @(p) nuga.validations.UndefinedValue('null operand'));
            ops{end + 1} = op('Algebra', 'BchCombinator (null operand)', {'bchCombinator'}, ...
                @(k, x) coeffs(bv(k, x.A).bchCombinator([])), @(p) nuga.validations.UndefinedValue('null operand'));

            % ---- Arithmetic ------------------------------------------------------------------
            ops{end + 1} = op('Arithmetic', 'operator +', {'plus'}, @(k, x) coeffs(bv(k, x.A) + bv(k, x.B)), ...
                @(p) nuga.validations.MatrixValue(p.A + p.B, sumScale(p)));
            ops{end + 1} = op('Arithmetic', 'operator −', {'minus'}, @(k, x) coeffs(bv(k, x.A) - bv(k, x.B)), ...
                @(p) nuga.validations.MatrixValue(p.A - p.B, sumScale(p)));
            ops{end + 1} = op('Arithmetic', 'operator * (bivector, scalar)', {'mtimes'}, ...
                @(k, x) coeffs(bv(k, x.A) * x.Scalar), @(p) nuga.validations.MatrixValue(p.A.scale(p.Scalar)));
            ops{end + 1} = op('Arithmetic', 'operator * (scalar, bivector)', {'mtimes'}, ...
                @(k, x) coeffs(x.Scalar * bv(k, x.A)), @(p) nuga.validations.MatrixValue(p.A.scale(p.Scalar)));
            ops{end + 1} = op('Arithmetic', 'operator /', {'mrdivide'}, @(k, x) coeffs(bv(k, x.A) / x.Scalar), ...
                @(p) nuga.validations.MatrixValue(p.A.scale(nuga.validations.DD.ONE / p.Scalar)));
            ops{end + 1} = op('Arithmetic', 'Normalize', {'normalize'}, @(k, x) coeffs(bv(k, x.A).normalize()), @normalizeTruth);
            ops{end + 1} = op('Arithmetic', 'NormalizeInPlace', {'normalizeInPlace'}, inPlace('normalizeInPlace'), ...
                @normalizeTruth);
            ops{end + 1} = op('Arithmetic', 'AddInPlace', {'addInPlace'}, inPlace('addInPlace', @(k, x) bv(k, x.B)), ...
                @(p) nuga.validations.MatrixValue(p.A + p.B, sumScale(p)));
            ops{end + 1} = op('Arithmetic', 'SubtractInPlace', {'subtractInPlace'}, ...
                inPlace('subtractInPlace', @(k, x) bv(k, x.B)), @(p) nuga.validations.MatrixValue(p.A - p.B, sumScale(p)));
            ops{end + 1} = op('Arithmetic', 'ScaleInPlace', {'scaleInPlace'}, inPlace('scaleInPlace', @(k, x) x.Scalar), ...
                @(p) nuga.validations.MatrixValue(p.A.scale(p.Scalar)));
            ops{end + 1} = op('Arithmetic', 'ScaleInPlace (NaN)', {'scaleInPlace'}, inPlace('scaleInPlace', @(k, x) NaN), ...
                @(p) nuga.validations.UndefinedValue('non-finite scale'));
            ops{end + 1} = op('Arithmetic', 'AddInPlace and SubtractInPlace (null operand)', {'addInPlace', 'subtractInPlace'}, ...
                inPlace('addInPlace', @(k, x) []), @(p) nuga.validations.UndefinedValue('null operand'));

            % ---- Generator actions, contractions and the support ------------------------------
            ops{end + 1} = op('Actions', 'ApplyMatrix', {'applyMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).applyMatrix(x.V)), @(p) action(p, 1));
            ops{end + 1} = op('Actions', 'LeftContractionWithVector', {'leftContractionWithVector'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).leftContractionWithVector(x.V)), @(p) action(p, -1));
            ops{end + 1} = op('Actions', 'RightContractionWithVector', {'rightContractionWithVector'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).rightContractionWithVector(x.V)), @(p) action(p, 1));
            ops{end + 1} = op('Support', 'ProjectVector', {'projectVector'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).projectVector(x.V)), @(p) projectionTruth(p, false));
            ops{end + 1} = op('Support', 'RejectionOfVector', {'rejectionOfVector'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).rejectionOfVector(x.V)), @(p) projectionTruth(p, true));
            ops{end + 1} = op('Support', 'SolveSupport', {'solveSupport'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).solveSupport(x.Support)), @solveTruth);

            % ---- Reflections and maps ----------------------------------------------------------
            ops{end + 1} = op('Maps', 'ReflectInHyperplane', {'reflectInHyperplane'}, ...
                @(k, x) coeffs(bv(k, x.A).reflectInHyperplane(x.Normal)), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.BivectorsAccuracyEvaluator.reflectHyperplane(p.M, p.A, p.Normal)));
            ops{end + 1} = op('Maps', 'ReflectInSubspace', {'reflectInSubspace'}, ...
                @(k, x) coeffs(bv(k, x.A).reflectInSubspace(subspaceOf(k, x))), @reflectSubspaceTruth);
            ops{end + 1} = op('Maps', 'MapUsing (matrix)', {'mapUsing'}, @(k, x) coeffs(bv(k, x.A).mapUsing(x.Map)), ...
                @(p) nuga.validations.MatrixValue(p.Map * p.A * p.Map.transpose()));
            ops{end + 1} = op('Maps', 'MapUsing (similitude exp(E))', {'mapUsing'}, ...
                @(k, x) coeffs(bv(k, x.A).mapUsing(bv(k, x.E).exp())), @rotorMapTruth);
            wrong = zeros(n + 1, 1);
            ops{end + 1} = op('Maps', 'Wrong vector dimension (ApplyMatrix)', {'applyMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).applyMatrix(wrong)), ...
                @(p) nuga.validations.UndefinedValue('dimension mismatch'));
            ops{end + 1} = op('Maps', 'Wrong vector dimension (ProjectVector)', {'projectVector'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).projectVector(wrong)), ...
                @(p) nuga.validations.UndefinedValue('dimension mismatch'));
            ops{end + 1} = op('Maps', 'Wrong vector dimension (SolveSupport)', {'solveSupport'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.A).solveSupport(wrong)), ...
                @(p) nuga.validations.UndefinedValue('dimension mismatch'));
            ops{end + 1} = op('Maps', 'Wrong vector dimension (ReflectInHyperplane)', {'reflectInHyperplane'}, ...
                @(k, x) coeffs(bv(k, x.A).reflectInHyperplane(wrong)), ...
                @(p) nuga.validations.UndefinedValue('dimension mismatch'));

            % ---- Exponentials and rotors (on E) ----------------------------------------------
            ops{end + 1} = op('Exponentials', 'ApplyExponential', {'applyExponential'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.E).applyExponential(x.Exponent, x.V)), ...
                @(p) expAction(p, p.Exponent));
            ops{end + 1} = op('Exponentials', 'ApplyExponential (t = 0)', {'applyExponential'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.E).applyExponential(0.0, x.V)), ...
                @(p) nuga.validations.MatrixValue(p.V));
            ops{end + 1} = op('Exponentials', 'ApplyExponentialViaTaylor', {'applyExponentialViaTaylor'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.E).applyExponentialViaTaylor(x.V)), ...
                @(p) expAction(p, nuga.validations.DD.ONE));
            ops{end + 1} = op('Exponentials', 'ApplyExponentialViaKrylov', {'applyExponentialViaKrylov'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.E).applyExponentialViaKrylov(x.V, x.Exponent, x.Krylov)), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.BivectorsAccuracyEvaluator.arnoldi(genE(p), p.V, ...
                p.Exponent, p.Krylov)));
            ops{end + 1} = op('Exponentials', 'ExpAsMatrix', {'expAsMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(bv(k, x.E).expAsMatrix()), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.DDMatrix.exp(genE(p))));
            ops{end + 1} = op('Exponentials', 'Exp (similarity matrix)', {'exp'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(bv(k, x.E).exp().getSimilarityMatrix()), ...
                @(p) nuga.validations.MatrixValue(nuga.validations.DDMatrix.exp(genE(p))));
            ops{end + 1} = op('Exponentials', 'GetCayleyTransformRotor', {'getCayleyTransformRotor'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(bv(k, x.E).getCayleyTransformRotor()), @cayleyTruth);
            ops{end + 1} = op('Exponentials', 'ApplyExponential (NaN exponent)', {'applyExponential'}, @nanExponent, ...
                @(p) nuga.validations.UndefinedValue('non-finite exponent'));
            ops{end + 1} = op('Exponentials', 'ApplyExponentialViaKrylov (NaN exponent)', {'applyExponentialViaKrylov'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.E).applyExponentialViaKrylov(x.V, NaN, x.Krylov)), ...
                @(p) nuga.validations.UndefinedValue('non-finite exponent'));
            ops{end + 1} = op('Exponentials', 'ApplyExponentialViaKrylov (m = 0)', {'applyExponentialViaKrylov'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(bv(k, x.E).applyExponentialViaKrylov(x.V, x.Exponent, 0)), ...
                @(p) nuga.validations.UndefinedValue('Krylov dimension 0'));

            % ---- Interpolation (on SmallA and SmallB) ----------------------------------------
            ops{end + 1} = op('Interpolation', 'Slerp', {'slerp'}, ...
                @(k, x) coeffs(bv(k, x.SmallA).slerp(bv(k, x.SmallB), x.Interpolation)), ...
                @(p) slerpTruth(p, p.Interpolation));
            for t = [0.0, 1.0, -0.5, 1.5]
                ops{end + 1} = op('Interpolation', sprintf('Slerp (t = %g)', t), {'slerp'}, ...
                    @(k, x) coeffs(bv(k, x.SmallA).slerp(bv(k, x.SmallB), t)), @(p) slerpTruth(p, t)); %#ok<AGROW>
            end
            ops{end + 1} = op('Interpolation', 'Slerp (NaN parameter)', {'slerp'}, ...
                @(k, x) coeffs(bv(k, x.SmallA).slerp(bv(k, x.SmallB), NaN)), ...
                @(p) nuga.validations.UndefinedValue('non-finite parameter'));

            % ---- Blade families ----------------------------------------------------------------
            recon = @(blades) obj.reconstruction(blades);
            ops{end + 1} = op('Blades', 'DecomposeToBlades', {'decomposeToBlades'}, ...
                @(k, x) recon(bv(k, x.A).decomposeToBlades()), @(p) nuga.validations.MatrixValue(p.A));
            ops{end + 1} = op('Blades', 'GetInvariantSubspaces', {'getInvariantSubspaces'}, ...
                @(k, x) recon(bv(k, x.A).getInvariantSubspaces()), @(p) nuga.validations.MatrixValue(p.A));
            ops{end + 1} = op('Blades', 'GetCommutingSubspaces', {'getCommutingSubspaces'}, ...
                @(k, x) recon(bv(k, x.A).getCommutingSubspaces()), @(p) nuga.validations.MatrixValue(p.A));
            ops{end + 1} = op('Blades', 'GetCanonicalSubspaces', {'getCanonicalSubspaces'}, ...
                @(k, x) recon(bv(k, x.A).getCanonicalSubspaces()), @canonicalSubspacesTruth);
            ops{end + 1} = op('Blades', 'Blade counts (rank / 2)', ...
                {'decomposeToBlades', 'getInvariantSubspaces', 'getCommutingSubspaces'}, @counts, @countsTruth, CONSISTENCY);

            catalog = ops;
        end
    end

    % ================================================================ module functions
    methods (Static, Hidden)
        function t = trace(a)
            %TRACE Sum of the diagonal of a DDMatrix (DD scalar).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if a.Rows == 0
                t = nuga.validations.DD.ZERO;
                return;
            end
            t = sum(diag(a.A));
        end

        function s = inner(l1, l2)
            %INNER <B1, B2> = -1/2 * tr(L1*L2).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            s = nuga.validations.DD.dd(-0.5) * nuga.validations.BivectorsAccuracyEvaluator.trace(l1 * l2);
        end

        function r = bracket(metric, x, y)
            %BRACKET [X, Y] with coefficients L_X*C_Y - L_Y*C_X = X*M*Y - Y*M*X.
            r = x * metric * y - y * metric * x;
        end

        function r = bch(metric, x, y)
            %BCH X + Y + 1/2[X,Y] + 1/12[X,[X,Y]] - 1/12[Y,[X,Y]] - 1/24[Y,[X,[X,Y]]].
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            br = @nuga.validations.BivectorsAccuracyEvaluator.bracket;
            xy = br(metric, x, y);
            xxy = br(metric, x, xy);
            yxy = br(metric, y, xy);
            yxxy = br(metric, y, xxy);
            one = nuga.validations.DD.ONE;
            twelfth = one / 12;
            r = x + y + xy.scale(nuga.validations.DD.dd(0.5)) + xxy.scale(twelfth) - yxy.scale(twelfth) ...
                - yxxy.scale(one / 24);
        end

        function total = pfaffian(c)
            %PFAFFIAN Pf(C) by expansion along the first remaining row, memoised over index subsets (DD scalar).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = c.Rows;
            if mod(n, 2) == 1
                total = nuga.validations.DD.ZERO;
                return;
            end
            entries = cell(n, n);
            for i = 1:n
                for j = i + 1:n
                    entries{i, j} = c.A(i, j);
                end
            end
            memo = containers.Map('KeyType', 'double', 'ValueType', 'any');
            total = nuga.validations.BivectorsAccuracyEvaluator.pfaffianOfMask(2 ^ n - 1, entries, n, memo);
        end

        function total = pfaffianOfMask(mask, entries, n, memo)
            %PFAFFIANOFMASK Pfaffian of the principal submatrix on the bits of mask (memo: containers.Map).
            if mask == 0
                total = nuga.validations.DD.ONE;
                return;
            end
            if isKey(memo, mask)
                total = memo(mask);
                return;
            end
            bits = bitget(mask, 1:n);
            i = find(bits, 1);
            rest = bitset(mask, i, 0);
            total = nuga.validations.DD.ZERO;
            position = 0;
            for j = i + 1:n
                if ~bitget(rest, j)
                    continue;
                end
                term = entries{i, j} * nuga.validations.BivectorsAccuracyEvaluator.pfaffianOfMask( ...
                    bitset(rest, j, 0), entries, n, memo);
                if mod(position, 2) == 0
                    total = total + term;
                else
                    total = total - term;
                end
                position = position + 1;
            end
            memo(mask) = total; %#ok<NASGU>
        end

        function s = logUnitScale(c)
            %LOGUNITSCALE ln(|C|_F / sqrt(n)) of a double matrix; -Inf for C = 0.
            nrm = norm(double(c), 'fro');
            if nrm == 0.0
                s = -Inf;
            else
                s = log(nrm / sqrt(size(c, 1)));
            end
        end

        function v = scaledInvariant(data, logScale)
            %SCALEDINVARIANT A [sign, log|x|] invariant as sign*exp(log|x| - logScale), or 0 for a zero value.
            sgn = sign(data(1));
            if logScale == -Inf
                if sgn == 0
                    v = nuga.validations.ScalarValue(nuga.validations.DD.dd(0.0));
                else
                    v = nuga.validations.ScalarValue(nuga.validations.DD.dd(Inf));
                end
                return;
            end
            if sgn == 0
                v = nuga.validations.ScalarValue(nuga.validations.DD.dd(0.0));
            else
                v = nuga.validations.ScalarValue(nuga.validations.DD.dd(sgn * exp(double(data(2)) - logScale)));
            end
        end

        function v = scaledTruth(value, logScale)
            %SCALEDTRUTH The truth value times exp(-logScale), compared absolutely (natural scale 1).
            if logScale == -Inf
                v = nuga.validations.ScalarValue(value, 1.0);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            v = nuga.validations.ScalarValue(value * nuga.validations.DD.dd(exp(-logScale)), 1.0);
        end

        function result = arnoldi(l, v, t, m)
            %ARNOLDI |v|*V_m*exp(t*H_m)*e_1 with two Gram-Schmidt passes; a breakdown (h <= 1e-13*|L|_F) ends early.
            %   Python orthogonalises against one basis vector at a time (modified Gram-Schmidt);
            %   this port projects on the whole basis per pass (classical, twice), equal to
            %   rounding in DD.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = l.Rows;
            m = min(double(m), n);
            one = nuga.validations.DD.ONE;
            vv = v.transpose() * v;
            beta = sqrt(vv.A(1, 1));
            if logical(beta == 0)
                result = nuga.validations.DDMatrix(n, 1);
                return;
            end
            basis = v.A * (one / beta);
            h = sym(zeros(m + 1, m));
            sizeH = m;
            scale = l.Norm;
            for j = 1:m
                w = l.A * basis(:, j);
                for pass = 1:2
                    d = basis(:, 1:j).' * w;
                    h(1:j, j) = h(1:j, j) + d;
                    w = w - basis(:, 1:j) * d;
                end
                nrm = sqrt(w.' * w);
                if j == m
                    break;
                end
                if ~(double(nrm) > 1e-13 * scale)
                    sizeH = j;
                    break;
                end
                h(j + 1, j) = nrm;
                basis = [basis, w * (one / nrm)]; %#ok<AGROW>
            end
            hm = nuga.validations.DDMatrix.wrap(h(1:sizeH, 1:sizeH), sizeH, sizeH);
            expH = nuga.validations.DDMatrix.exp(hm.scale(t));
            result = nuga.validations.DDMatrix.wrap(basis(:, 1:sizeH) * (beta * expH.A(:, 1)), n, 1);
        end

        function r = reflectHyperplane(metric, c, normal)
            %REFLECTHYPERPLANE R*C*R' with R = I - 2*n*n'*M/<n, n>.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = metric.Rows;
            mn = metric * normal;
            nm = normal * mn.transpose();
            rm = nuga.validations.DDMatrix.identity(n) - nm.scale( ...
                nuga.validations.DD.dd(2.0) / nuga.validations.OracleCommon.normSq(metric, normal));
            r = rm * c * rm.transpose();
        end

        function w = wedge(u, v)
            %WEDGE u*v' - v*u' (coefficients of u ^ v).
            w = u * v.transpose() - v * u.transpose();
        end

        function result = orthonormal(columns)
            %ORTHONORMAL Two-pass classical Gram-Schmidt in doubles (C# Orthonormal).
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

        function s = wideScale(random, maxExponent)
            %WIDESCALE 10^(-6 + (maxExponent + 6)*u).
            s = 10.0 ^ (-6.0 + (maxExponent + 6.0) * random.nextDouble());
        end

        function w = signedWeight(random)
            %SIGNEDWEIGHT +-(0.5 + 1.5u) (sign drawn first).
            if random.next(2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            w = sgn * (0.5 + 1.5 * random.nextDouble());
        end

        function r = normRatio(frame, v)
            %NORMRATIO <v, v>_M / |v|^2 as a double (0 for v = 0).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            ee = v.transpose() * v;
            e = ee.A(1, 1);
            if logical(e == 0)
                r = 0.0;
            else
                r = double(nuga.validations.OracleCommon.normSq(frame.Metric, v) / e);
            end
        end
    end
end

% =================================================================== local helpers (catalog)
% Names must not shadow operator functions (le, lt, plus, ...): local functions take precedence.

function o = op(group, name, covers, invoke, oracle, kind)
    %OP One entry of the operation catalog.
if nargin < 6
    kind = nuga.validations.OperationKind.VALUE;
end
o = nuga.validations.Operation(name, group, covers, invoke, oracle, kind);
end

function b = bv(k, c)
    %BV Library bivector of a coefficient matrix.
b = k.Space.bivectorFromCoefficientsMatrix(c);
end

function v = coeffs(b)
    %COEFFS Matrix value of the coefficients of a bivector.
v = nuga.validations.OracleCommon.mat(b.CoefficientsMatrix);
end

function m = genA(p)
    %GENA Generator A*M in quadruple precision (cached).
m = p.cached('la', @() p.A * p.M);
end

function m = genB(p)
    %GENB Generator B*M in quadruple precision (cached).
m = p.cached('lb', @() p.B * p.M);
end

function m = genE(p)
    %GENE Generator E*M of the bivector used in exponentials (cached).
m = p.cached('le', @() p.E * p.M);
end

function s = supportOf(p)
    %SUPPORTOF Numerical support of A (cached).
s = p.cached('support_a', @() nuga.validations.NumericalSupport.of(p.A, p.M));
end

function x = cNorm(c)
    %CNORM Norm of a coefficient matrix.
x = c.Norm;
end

function x = lNorm(p, c)
    %LNORM Bound of the norm of the generator C*M.
x = p.Mu * c.Norm;
end

function s = innerL(l1, l2)
    %INNERL Inner product -trace(L1*L2)/2 of two generators.
s = nuga.validations.BivectorsAccuracyEvaluator.inner(l1, l2);
end

function x = sumScale(p)
    %SUMSCALE Error unit of the sums of A and B.
x = cNorm(p.A) + cNorm(p.B);
end

function d = pfaffianData(b)
    %PFAFFIANDATA [sign, log] of the library Pfaffian.
[sgn, logAbs] = b.pfaffian();
d = [sgn, logAbs];
end

function d = determinantData(b)
    %DETERMINANTDATA [sign, log] of the library determinant.
[sgn, logAbs] = b.determinant();
d = [sgn, logAbs];
end

function v = dataFlags(k, x)
    %DATAFLAGS Dimensions, grade and tolerances of a bivector.
b = bv(k, x.A);
t = b.Tolerances;
v = nuga.validations.OracleCommon.flags(b.Dimensions, 2, b.BaseSpace.Dimensions, t.Zero, t.Geometric, t.Equivalence, t.Rank);
end

function v = skewStorage(k, x)
    %SKEWSTORAGE Counts stored entries that break C = -C.' exactly.
c = double(bv(k, x.A).CoefficientsMatrix);
n = size(c, 1);
mismatches = 0;
for j = 1:n
    if c(j, j) ~= 0.0
        mismatches = mismatches + 1;
    end
    for i = 1:j - 1
        if c(j, i) ~= -c(i, j)
            mismatches = mismatches + 1;
        end
    end
end
v = nuga.validations.OracleCommon.flags(mismatches);
end

function v = enumerateActual(k, x)
    %ENUMERATEACTUAL The entries listed by enumerateIndexed as one column.
entries = bv(k, x.A).enumerateIndexed();
if isempty(entries)
    v = nuga.validations.StorageValue(zeros(0, 1));
    return;
end
[~, order] = sortrows([[entries.J].', [entries.I].']);
entries = entries(order);
data = zeros(3 * numel(entries), 1);
for t = 1:numel(entries)
    value = entries(t).Value;
    if value == 0.0
        value = 0.0;
    end
    data(3 * t - 2:3 * t) = [entries(t).I; entries(t).J; value];
end
v = nuga.validations.StorageValue(data);
end

function v = enumerateTruth(p)
    %ENUMERATETRUTH Reference value of EnumerateIndexed.
h = p.A.toReal();
data = zeros(0, 1);
for j = 2:p.N
    for i = 1:j - 1
        value = h(i, j);
        if value == 0.0
            value = 0.0;
        end
        data = [data; i; j; value]; %#ok<AGROW>
    end
end
v = nuga.validations.StorageValue(data);
end

function v = simpleDecision(p)
    %SIMPLEDECISION Expected decision of IsSimpleBlade.
c = p.A;
nrm = c.Norm;
if nrm == 0.0
    v = nuga.validations.DecisionValue(true, 0.0, p.Tol.Equivalence);
    return;
end
half = nuga.validations.DD.dd(0.5) * c.frobeniusNormSquared();
r = c * c * c + c.scale(half);
residual = r.Norm;
q = residual / (0.5 * nrm * nrm * nrm);
v = nuga.validations.DecisionValue(q <= p.Tol.Equivalence, q, p.Tol.Equivalence);
end

function v = quadTruth(p)
    %QUADTRUTH Reference value of QuadBladeNormSquared.
ns = innerL(genA(p), genA(p));
l2 = genA(p) * genA(p);
scale = lNorm(p, p.A);
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(2.0) * ns * ns ...
    - nuga.validations.BivectorsAccuracyEvaluator.trace(l2 * l2), scale ^ 4);
end

function v = metricDistance(p)
    %METRICDISTANCE Reference metric distance of A and B.
d = genA(p) - genB(p);
v = nuga.validations.ScalarValue(sqrt(abs(innerL(d, d))));
end

function v = euclideanDistance(p)
    %EUCLIDEANDISTANCE Reference Euclidean distance of A and B.
d = p.A - p.B;
v = nuga.validations.ScalarValue(sqrt(nuga.validations.DD.dd(0.5) * d.frobeniusNormSquared()));
end

function v = killingTruth(p)
    %KILLINGTRUTH Reference value of KillingForm.
if p.N <= 2
    value = nuga.validations.DD.ZERO;
else
    value = nuga.validations.DD.dd(-2.0 * (p.N - 2)) * innerL(genA(p), genB(p));
end
v = nuga.validations.ScalarValue(value, 2.0 * max(p.N - 2, 0) * 0.5 * lNorm(p, p.A) * lNorm(p, p.B));
end

function v = bracketTruth(p)
    %BRACKETTRUTH Reference value of Commutator, AdjointAction.
v = nuga.validations.MatrixValue(nuga.validations.BivectorsAccuracyEvaluator.bracket(p.M, p.A, p.B), ...
    2.0 * lNorm(p, p.A) * cNorm(p.B));
end

function v = normalizeTruth(p)
    %NORMALIZETRUTH Reference value of Normalize, NormalizeInPlace.
ns = innerL(genA(p), genA(p));
reference = p.Tol.Zero * p.Mu * p.Mu * 0.5 * double(p.A.frobeniusNormSquared());
magnitude = abs(double(ns));
if reference == 0.0 || magnitude <= 1e-2 * reference
    v = nuga.validations.MatrixValue(p.A);
    return;
end
if magnitude < 1e2 * reference
    v = [];
    return;
end
v = nuga.validations.MatrixValue(p.A.scale(nuga.validations.DD.ONE / sqrt(abs(ns))));
end

function f = inPlace(method, varargin)
    %INPLACE Operation that calls an in-place method and returns the changed bivector.
argFns = varargin;
f = @(k, x) invokeInPlace(k, x, method, argFns);
end

function v = invokeInPlace(k, x, method, argFns)
    %INVOKEINPLACE Call an in-place method on a new bivector and return its coefficients.
b = bv(k, x.A);
args = cellfun(@(fn) fn(k, x), argFns, 'UniformOutput', false);
b.(method)(args{:});
v = coeffs(b);
end

function v = action(p, sgn)
    %ACTION Reference value of sgn * L * v.
lv = genA(p) * p.V;
v = nuga.validations.MatrixValue(lv.scale(nuga.validations.DD.dd(sgn)), lNorm(p, p.A) * p.V.Norm);
end

function v = projectionTruth(p, rejection)
    %PROJECTIONTRUTH Reference value of ProjectVector, RejectionOfVector.
support = supportOf(p);
if support.Rank < 0 || support.Ambiguous || isempty(support.Projector)
    v = [];
    return;
end
projected = support.Projector * p.V;
if rejection
    v = nuga.validations.MatrixValue(p.V - projected, p.V.Norm);
else
    v = nuga.validations.MatrixValue(projected, p.V.Norm);
end
end

function v = solveTruth(p)
    %SOLVETRUTH Reference value of SolveSupport.
support = supportOf(p);
if support.Rank < 0 || support.Ambiguous || isempty(support.Projector)
    v = [];
    return;
end
if support.Rank == 0
    v = nuga.validations.MatrixValue(nuga.validations.DDMatrix(p.N, 1), p.Support.Norm);
    return;
end
lq = genA(p) * support.Q;
gram = lq.transpose() * lq;
z = gram.solve(lq.transpose() * p.Support);
v = nuga.validations.MatrixValue(support.Q * z);
end

function s = subspaceOf(k, x)
    %SUBSPACEOF Library blade of the test problem (a scalar when it has no columns).
if size(x.SubBasis, 2) == 0
    s = k.Space.scalar(x.SubWeight);
else
    s = k.Space.subspace(x.SubBasis, x.SubWeight, true);
end
end

function v = reflectSubspaceTruth(p)
    %REFLECTSUBSPACETRUTH Reference value of ReflectInSubspace.
q = p.SubBasis;
if q.Columns == 0 || q.Columns == p.N
    v = nuga.validations.MatrixValue(p.A);
    return;
end
gram = q.transpose() * (p.M * q);
singular = svd(gram.toReal());
if ~(singular(end) > 1e-8 * singular(1))
    v = [];
    return;
end
projector = q * gram.solve(q.transpose() * p.M);
r = projector.scale(nuga.validations.DD.dd(2.0)) - nuga.validations.DDMatrix.identity(p.N);
v = nuga.validations.MatrixValue(r * p.A * r.transpose());
end

function v = rotorMapTruth(p)
    %ROTORMAPTRUTH Reference value of MapUsing (similitude exp(E)).
rotor = nuga.validations.DDMatrix.exp(genE(p));
v = nuga.validations.MatrixValue(rotor * p.A * rotor.transpose());
end

function v = expAction(p, t)
    %EXPACTION Reference value of exp(t*L)*v.
v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.exp(genE(p).scale(t)) * p.V);
end

function v = cayleyTruth(p)
    %CAYLEYTRUTH Reference value of GetCayleyTransformRotor.
identity = nuga.validations.DDMatrix.identity(p.N);
ipl = identity + genE(p);
singular = svd(ipl.toReal());
if ~(singular(end) > 1e-10 * singular(1))
    v = [];
    return;
end
v = nuga.validations.MatrixValue(ipl.solve(identity - genE(p)));
end

function v = nanExponent(k, x)
    %NANEXPONENT applyExponential must reject a NaN exponent.
bv(k, x.E).applyExponential(NaN, x.V);
v = nuga.validations.OracleCommon.flags(true);
end

function v = slerpTruth(p, t)
    %SLERPTRUTH Reference value of Slerp.
if t <= 0.0
    v = nuga.validations.MatrixValue(p.SmallA);
    return;
end
if t >= 1.0
    v = nuga.validations.MatrixValue(p.SmallB);
    return;
end
if p.Tol.PseudoEuclidean
    mInv = p.Frame.MetricInverse;
    r0 = nuga.validations.DDMatrix.exp(p.SmallA * p.M);
    r1 = nuga.validations.DDMatrix.exp(p.SmallB * p.M);
    inverse = mInv * r0.transpose() * p.M;
    relative = nuga.validations.DDMatrix.principalLog(inverse * r1);
    step = nuga.validations.DDMatrix.exp(relative.scale(nuga.validations.DD.dd(t)));
    l = nuga.validations.DDMatrix.principalLog(r0 * step);
    v = nuga.validations.MatrixValue(l * mInv);
    return;
end
z = nuga.validations.BivectorsAccuracyEvaluator.bch(p.M, -p.SmallA, p.SmallB).scale(nuga.validations.DD.dd(t));
v = nuga.validations.MatrixValue(nuga.validations.BivectorsAccuracyEvaluator.bch(p.M, p.SmallA, z));
end

function v = canonicalSubspacesTruth(p)
    %CANONICALSUBSPACESTRUTH Reference value of GetCanonicalSubspaces.
threshold = p.Tol.Zero * p.A.maxAbs();
a = p.A.A;
drop = ~(abs(double(a)) > threshold);
if any(drop(:))
    a(drop) = nuga.validations.DD.ZERO;
end
v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.wrap(a, p.A.Rows, p.A.Columns));
end

function v = counts(k, x)
    %COUNTS Numbers of blades returned by the three decompositions.
b = bv(k, x.A);
v = nuga.validations.OracleCommon.flags(numel(b.decomposeToBlades()), numel(b.getInvariantSubspaces()), ...
    numel(b.getCommutingSubspaces()));
end

function v = countsTruth(p)
    %COUNTSTRUTH Reference value of Blade counts (rank / 2).
support = supportOf(p);
if support.Rank < 0 || support.Ambiguous
    v = [];
    return;
end
planes = floor(support.Rank / 2);
v = nuga.validations.OracleCommon.flags(planes, planes, planes);
end
